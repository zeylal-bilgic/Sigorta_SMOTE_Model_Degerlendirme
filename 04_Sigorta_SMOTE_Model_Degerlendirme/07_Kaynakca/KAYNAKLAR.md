# Kaynaklar ve kapsam

- Veri: Stedy, `Machine-Learning-with-R-datasets/insurance.csv`: https://github.com/stedy/Machine-Learning-with-R-datasets/blob/master/insurance.csv (projedeki kopya: `data/insurance.csv`).
- SMOTENC API: imbalanced-learn resmi dokümantasyonu: https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html
- scikit-learn: modelleme, veri bölme, ön işleme ve sınıflandırma metrikleri için resmi dokümantasyon: https://scikit-learn.org/stable/
- imbalanced-learn: SMOTE uygulaması ve resmi API dokümantasyonu: https://imbalanced-learn.org/stable/

Veri seti bir eğitim örneğidir; gerçek sigorta şirketi portföyünü temsil ettiği, güncel olduğu veya sağlık harcaması için nedensel sonuç verdiği iddia edilmemektedir. `charges > 20,000` eşiği bu projede sınıflandırma hedefini üretmek üzere seçilmiştir; resmi sigorta sınıfı veya klinik karar eşiği değildir.
