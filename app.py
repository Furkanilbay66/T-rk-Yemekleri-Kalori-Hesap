from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
import random

app = Flask(__name__)

# === MODELLERİ YÜKLE ===
try:
    model = joblib.load('models/en_iyi_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    feature_names = joblib.load('models/ozellik_isimleri.pkl')
    label_encoders = joblib.load('models/label_encoder.pkl')
    print("✅ Modeller başarıyla yüklendi!")
except FileNotFoundError as e:
    print(f"❌ Model dosyası bulunamadı: {e}")
    print("Lütfen önce 'python model_training.py' çalıştırın.")
    exit()

# İşlenmiş yemek veritabanını yükle
try:
    foods_df = pd.read_csv('models/islenmis_yemekler.csv')
    print("✅ Yemek veritabanı yüklendi!")
except FileNotFoundError:
    foods_df = pd.read_csv('turk_yemekleri.csv')
    print("⚠️ Ana veri seti kullanılıyor")

# Kategori renkleri
kategori_renkleri = {
    'Kebap ve Et Yemekleri': 'danger',
    'Hamur İşleri': 'warning',
    'Tatlılar': 'pink',
    'Çorbalar': 'info',
    'Pilav ve Tahıllar': 'success',
    'Zeytinyağlılar': 'success',
    'Sebze Yemekleri': 'success',
    'Meze ve Salatalar': 'primary',
    'İçecekler': 'secondary',
    'Diğer': 'secondary'
}

@app.route('/')
def index():
    random_foods = foods_df.sample(min(10, len(foods_df)))[['Yemek', 'Porsiyon', 'Kalori', 'Kategori']].to_dict('records')
    return render_template('index.html', 
                         random_foods=random_foods,
                         kategori_renkleri=kategori_renkleri)

@app.route('/tahmin', methods=['POST'])
def tahmin():
    try:
        yemek_adi = request.form.get('yemek_adi', '')
        porsiyon_gram = float(request.form.get('porsiyon_gram', 100))
        
        yemek_data = foods_df[foods_df['Yemek'].str.lower().str.contains(yemek_adi.lower())]
        
        if len(yemek_data) == 0:
            return render_template('sonuc.html', 
                                 hata=f"'{yemek_adi}' bulunamadı. Lütfen farklı bir yemek deneyin.")
        
        yemek_satir = yemek_data.iloc[0]
        
        kategori = yemek_satir['Kategori']
        kategori_kod = label_encoders['Kategori'].transform([kategori])[0]
        
        orijinal_gram = yemek_satir['Gram']
        olcek_faktoru = porsiyon_gram / orijinal_gram
        ayarlanmis_kalori = yemek_satir['Kalori'] * olcek_faktoru
        ayarlanmis_yogunluk = ayarlanmis_kalori / porsiyon_gram
        
        ozellikler = {
            'Gram': porsiyon_gram,
            'Kalori_Yogunlugu': ayarlanmis_yogunluk,
            'Kategori_Kod': kategori_kod
        }
        
        df_veri = pd.DataFrame([ozellikler])
        df_veri = df_veri[feature_names]
        veri_scaled = scaler.transform(df_veri)
        
        tahmin = model.predict(veri_scaled)[0]
        tahmin = round(tahmin, 2)
        
        benzer_yemekler = foods_df[foods_df['Kategori'] == kategori].sample(min(5, len(foods_df)))[['Yemek', 'Porsiyon', 'Kalori']].to_dict('records')
        
        return render_template('sonuc.html',
                             tahmin=tahmin,
                             yemek_adi=yemek_satir['Yemek'],
                             porsiyon_gram=porsiyon_gram,
                             orijinal_porsiyon=yemek_satir['Porsiyon'],
                             orijinal_kalori=yemek_satir['Kalori'],
                             kategori=kategori,
                             benzer_yemekler=benzer_yemekler,
                             kategori_renkleri=kategori_renkleri)
                             
    except Exception as e:
        return render_template('sonuc.html', 
                             hata=f"Bir hata oluştu: {str(e)}")

@app.route('/ara', methods=['POST'])
def ara():
    query = request.form.get('q', '').lower()
    if len(query) < 2:
        return jsonify([])
    
    results = foods_df[foods_df['Yemek'].str.lower().str.contains(query)]
    results = results.head(10)[['Yemek', 'Porsiyon', 'Kalori', 'Kategori']].to_dict('records')
    return jsonify(results)

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    os.makedirs('templates', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)