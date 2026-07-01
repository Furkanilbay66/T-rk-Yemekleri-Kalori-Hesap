import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import re
import warnings
warnings.filterwarnings('ignore')

# === MODELLER KLASÖRÜNÜ OLUŞTUR ===
os.makedirs('models', exist_ok=True)
print("✅ models klasörü oluşturuldu")

print("🍲 Türk yemekleri veri seti yükleniyor...")

# Veri setini yükle - FARKLI ENCODING DENE
try:
    # Önce UTF-8 dene
    df = pd.read_csv('turk_yemekleri.csv', encoding='utf-8')
    print("✅ UTF-8 ile yüklendi")
except UnicodeDecodeError:
    try:
        # ISO-8859-9 dene (Türkçe için)
        df = pd.read_csv('turk_yemekleri.csv', encoding='iso-8859-9')
        print("✅ ISO-8859-9 ile yüklendi")
    except UnicodeDecodeError:
        try:
            # Windows-1254 dene
            df = pd.read_csv('turk_yemekleri.csv', encoding='windows-1254')
            print("✅ Windows-1254 ile yüklendi")
        except UnicodeDecodeError:
            try:
                # Latin-1 dene
                df = pd.read_csv('turk_yemekleri.csv', encoding='latin-1')
                print("✅ Latin-1 ile yüklendi")
            except:
                # En son çare: UTF-16
                df = pd.read_csv('turk_yemekleri.csv', encoding='utf-16')
                print("✅ UTF-16 ile yüklendi")

print(f"✅ Veri seti başarıyla yüklendi! ({len(df)} yemek)")
print(f"📋 Sütunlar: {df.columns.tolist()}")

# === VERİ ÖN İŞLEME ===
print("\n🔄 Veri ön işleme başlıyor...")

# Kalori sütununu temizle
df['Kalori'] = pd.to_numeric(df['Kalori'], errors='coerce')
df = df.dropna(subset=['Kalori'])

# Porsiyon gramajını çıkar
def extract_grams(porsiyon):
    if pd.isna(porsiyon):
        return 100
    match = re.search(r'\((\d+)\s*g', str(porsiyon))
    if match:
        return float(match.group(1))
    match = re.search(r'(\d+)\s*g', str(porsiyon))
    if match:
        return float(match.group(1))
    match = re.search(r'\((\d+)\s*ml', str(porsiyon))
    if match:
        return float(match.group(1))
    return 100

df['Gram'] = df['Porsiyon'].apply(extract_grams)

# Yemek kategorisi çıkar
def yemek_kategorisi(yemek_adi):
    if pd.isna(yemek_adi):
        return 'Diğer'
    
    yemek_adi = str(yemek_adi).lower()
    
    kategoriler = {
        'Kebap ve Et Yemekleri': ['kebap', 'döner', 'köfte', 'şiş', 'kavurma', 'pirzola', 'tantuni', 'kuzu', 'tavuk', 'et'],
        'Hamur İşleri': ['börek', 'pide', 'lahmacun', 'mantı', 'poğaça', 'simit', 'açma'],
        'Tatlılar': ['baklava', 'kadayıf', 'künefe', 'sütlaç', 'muhallebi', 'güllaç', 'şekerpare', 'tulumba', 'lokma', 'pasta', 'kek', 'kurabiye', 'cheesecake'],
        'Çorbalar': ['çorbası', 'ezogelin', 'tarhana', 'mercimek', 'domates', 'yoğurt'],
        'Pilav ve Tahıllar': ['pilav', 'bulgur'],
        'Zeytinyağlılar': ['zeytinyağlı', 'dolma', 'sarma', 'enginar', 'fasulye', 'barbunya'],
        'Sebze Yemekleri': ['türlü', 'karnıyarık', 'mücver', 'menemen', 'çılbır', 'ıspanak', 'patlıcan'],
        'Meze ve Salatalar': ['cacık', 'haydari', 'ezme', 'piyaz', 'humus', 'çiğ köfte', 'salata'],
        'İçecekler': ['ayran', 'şalgam', 'boza', 'sahlep', 'çay', 'kahve']
    }
    
    for kategori, anahtarlar in kategoriler.items():
        for anahtar in anahtarlar:
            if anahtar in yemek_adi:
                return kategori
    return 'Diğer'

df['Kategori'] = df['Yemek'].apply(yemek_kategorisi)
df['Kalori_Yogunlugu'] = df['Kalori'] / df['Gram']

print(f"✅ Temizlenmiş veri boyutu: {df.shape}")
print(f"📊 Kategoriler: {df['Kategori'].unique()}")

# Özellikler
features = ['Gram', 'Kalori_Yogunlugu']
label_encoders = {}

for col in ['Kategori']:
    le = LabelEncoder()
    df[f'{col}_Kod'] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
    features.append(f'{col}_Kod')

X = df[features]
y = df['Kalori']

# Eğitim ve test setine ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Verileri ölçeklendir
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✅ Eğitim seti: {X_train.shape[0]} örnek")
print(f"✅ Test seti: {X_test.shape[0]} örnek")

# === MODELLERİ EĞİT ===
print("\n🤖 Modeller eğitiliyor...")

modeller = {
    'Linear Regresyon': LinearRegression(),
    'Karar Ağacı': DecisionTreeRegressor(random_state=42),
    'Rastgele Orman': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Artırma': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'SVR': SVR(kernel='rbf'),
    'KNN': KNeighborsRegressor(n_neighbors=5)
}

sonuclar = {}

for isim, model in modeller.items():
    print(f"\n   📌 {isim} eğitiliyor...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    
    sonuclar[isim] = {
        'R2 Skoru': r2,
        'RMSE': rmse,
        'MAE': mae,
        'model': model
    }
    print(f"      ✅ R²: {r2:.4f}, RMSE: {rmse:.2f}, MAE: {mae:.2f}")

# === EN İYİ MODELİ SEÇ ===
print("\n🏆 En iyi model seçiliyor...")
en_iyi_isim = max(sonuclar, key=lambda x: sonuclar[x]['R2 Skoru'])
en_iyi_model = sonuclar[en_iyi_isim]['model']

print(f"✅ En iyi model: {en_iyi_isim} (R²: {sonuclar[en_iyi_isim]['R2 Skoru']:.4f})")

# Modeli ve scaler'ı kaydet
joblib.dump(en_iyi_model, 'models/en_iyi_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(features, 'models/ozellik_isimleri.pkl')
joblib.dump(label_encoders, 'models/label_encoder.pkl')
df.to_csv('models/islenmis_yemekler.csv', index=False, encoding='utf-8')

print("\n✅ Model ve scaler başarıyla kaydedildi!")

# Sonuçları göster
print("\n📊 Model Performans Karşılaştırması:")
print("-" * 60)
print(f"{'Model':20} | {'R² Skoru':10} | {'RMSE':10} | {'MAE':10}")
print("-" * 60)
for isim, metrikler in sonuclar.items():
    print(f"{isim:20} | {metrikler['R2 Skoru']:.4f}    | {metrikler['RMSE']:.2f}   | {metrikler['MAE']:.2f}")
print("-" * 60)

# Örnek tahmin
print("\n🔮 Örnek tahmin:")
test_ornek = X_test.iloc[0].values.reshape(1, -1)
test_ornek_scaled = scaler.transform(test_ornek)
gercek = y_test.iloc[0]
tahmin = en_iyi_model.predict(test_ornek_scaled)[0]
print(f"Gerçek: {gercek:.2f} cal, Tahmin: {tahmin:.2f} cal")