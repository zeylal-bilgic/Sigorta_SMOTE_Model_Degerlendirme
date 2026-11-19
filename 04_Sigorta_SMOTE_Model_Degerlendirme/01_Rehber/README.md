# Sigorta verisinde SMOTE ve model değerlendirme

Bu proje, sağlık sigortası maliyeti örnek verisinde `charges > 20,000 USD` kayıtlarını yüksek maliyet sınıfı olarak işaretler. Kaynaktaki birebir aynı yinelenen satır modelleme öncesinde tekilleştirilir; böylece aynı kayıt eğitim ve test kümelerine birlikte düşmez. Lojistik Regresyon ve Random Forest modelleri; SMOTE uygulanmayan temel durum, yalnızca eğitim verisine kategorileri koruyan SMOTENC uygulanan doğru durum ve tüm veri üzerinde SMOTENC uygulanarak veri sızıntısı oluşturulan geçersiz eğitim gösterimiyle karşılaştırılır.

## Başlatma

Windows'ta `run_project.bat` dosyasını çift tıklayın. Dosya, gerekli paketleri proje klasöründeki `.venv\Lib\site-packages` alanına kurar ve bilgisayardaki Python 3.14 ile analizi çalıştırır. Paketler zaten varsa yeniden indirmez. İnternet erişimi yalnızca paket kurulumu gerektiğinde kullanılır. Hazır analiz çıktıları `reports` klasöründedir.

Komut satırından çalıştırmak için proje klasöründe:

```powershell
$env:PYTHONPATH="$PWD\.venv\Lib\site-packages"
& "C:\Users\zeynp\AppData\Local\Python\pythoncore-3.14-64\python.exe" python\run_analysis.py
```

## Dosyalar

- `data/insurance.csv`: Kaynak veri (1.338 satır); modelleme öncesi birebir yinelenen 1 satır çıkarılır, modelleme 1.337 satırla yapılır.
- `python/run_analysis.py`: Hedefi üretir, bölme/ön işleme/SMOTENC akışlarını kurar ve metrikleri hesaplar.
- `reports/`: Sınıf özeti, model metrikleri, test tahminleri ve grup özetleri.
- `sql/`: MySQL tablo yapısı ve temel analiz sorguları.
- `excel/`: Sonuç özeti ve veriler.
- `guide/`: Ayrıntılı öğrenme ve mülakat rehberi.
- `presentation/`: Proje sunumu.

## Önemli metodoloji notu

Model başarısı olarak yalnızca `SMOTENC: train only (correct)` ve `No SMOTE baseline` yaklaşımındaki, daha önce ayrılmış ve SMOTENC görmemiş test kümesi sonuçları değerlendirilmelidir. `SMOTENC: before split (INVALID leakage demo)` satırı bilerek hatalıdır: test kayıtları da veri hazırlama ve SMOTENC sırasında kullanılmıştır. Bu satırın skorları adil/gerçek performans tahmini değildir; başarı iddiası olarak sunulmamalıdır.

SMOTE sentetik örnek üretir; gerçek yeni müşteriler veya yeni gözlemler üretmez. Bu uygulama eğitim amaçlıdır. Yüksek maliyet sınıfı etiketi `charges > 20,000` kuralı ile türetilmiştir. Veri küçük ve tek bir açık örnek veri setidir; sonuçlar operasyonel, tıbbi ya da sigorta fiyatlama kararı için uygun değildir.
