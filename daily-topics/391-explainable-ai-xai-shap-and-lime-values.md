# Explainable AI (XAI): SHAP and LIME Values

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations of Explainable AI](#2-theoretical-foundations-of-explainable-ai)
- [3. SHAP and LIME Methodologies](#3-shap-and-lime-methodologies)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction

In the contemporary landscape of **Artificial Intelligence (AI)** and **Machine Learning (ML)**, the deployment of highly complex models—such as deep neural networks, ensemble tree methods, and large language models—has yielded unprecedented predictive accuracy. However, this superior performance frequently comes at the expense of **interpretability**. These complex architectures are often characterized as **black-box models**, implying that their internal mechanics and decision-making pathways remain obscure to human operators. 

The opacity of black-box models presents substantial risks in high-stakes domains such as healthcare, finance, legal systems, and autonomous driving. In these sectors, understanding *why* a model reached a specific conclusion is equally as important as the prediction itself. **Explainable AI (XAI)** emerges as a critical paradigm to bridge this gap, aiming to render machine learning models transparent, accountable, and understandable to human stakeholders. Two of the most prominent frameworks within the XAI domain are **SHAP (SHapley Additive exPlanations)** and **LIME (Local Interpretable Model-agnostic Explanations)**. This document provides a rigorous academic and technical overview of these methodologies, detailing their theoretical underpinnings, practical applications, and implementation details.

---

### 2. Theoretical Foundations of Explainable AI

The primary objective of **Explainable AI** is to construct methods that produce human-understandable explanations for the predictions and behaviors of machine learning models. To contextualize XAI, it is necessary to distinguish between two foundational concepts: **interpretability** and **explainability**. Interpretability refers to the degree to which a human can comprehend the cause-and-effect relationship within a system intrinsically. Conversely, explainability refers to the post-hoc capacity of a secondary mechanism to clarify the internal reasoning of an opaque model.

XAI methodologies are generally categorized along two distinct dimensions:
1. **Global vs. Local Explanations**: **Global explanations** attempt to elucidate the entire logic and behavior of the model across the entire input space, mapping how different features contribute to overall outcomes. **Local explanations**, on the other hand, focus on a single prediction, explaining why the model rendered a specific decision for a particular instance.
2. **Model-Specific vs. Model-Agnostic Approaches**: **Model-specific approaches** rely on the internal architecture of a specific algorithm (e.g., coefficients in linear regression or split criteria in decision trees). **Model-agnostic approaches** treat the predictive model as an immutable black box, analyzing inputs and outputs without requiring knowledge of the internal weights or structures. Both SHAP and LIME primarily function as model-agnostic local explanation frameworks, though SHAP possesses extensions for global interpretation as well.

---

### 3. SHAP and LIME Methodologies

#### LIME (Local Interpretable Model-agnostic Explanations)
Introduced by Ribeiro, Singh, and Guestrin (2016), **LIME** is built on the premise that while a complex global model is highly non-linear and intricate, it can be approximated by a simpler, interpretable model (such as a sparse linear regression model or a decision tree) in the immediate locality of a specific prediction. 

The algorithmic procedure of LIME involves the following steps:
1. **Perturbation**: Given a specific instance to explain, LIME generates a new dataset by perturbing the feature values of the instance (e.g., turning pixels on and off in an image, or modifying words in a text).
2. **Prediction**: The complex black-box model evaluates all the perturbed instances, generating corresponding predictions.
3. **Weighting**: LIME calculates the distance between the perturbed instances and the original instance, assigning proximity weights using a kernel function (e.g., an exponential smoothing kernel).
4. **Surrogate Training**: An interpretable surrogate model (e.g., Ridge regression) is trained on the weighted perturbation dataset. The coefficients of this surrogate model serve as the local explanation, indicating which features drove the specific prediction.

Mathematically, LIME optimizes the following objective function:
$$\xi(x) = \arg\min_{g \in G} \mathcal{L}(f, g, \pi_x) + \Omega(g)$$
Where $f$ is the original black-box model, $g$ is the interpretable surrogate model chosen from a class of models $G$, $\mathcal{L}$ is a measure of unfaithfulness of $g$ in approximating $f$ within the locality defined by proximity measure $\pi_x$, and $\Omega(g)$ is a measure of complexity of the surrogate model.

#### SHAP (SHapley Additive exPlanations)
Developed by Lundberg and Lee (2017), **SHAP** roots its theoretical foundation in cooperative game theory, specifically utilizing **Shapley values**. Shapley values provide a rigorous mathematical approach to fair attribution, determining how to distribute the payout (the model prediction) among the players (the input features) based on their marginal contributions across all possible feature coalitions.

SHAP unifies several existing additive feature attribution methods under a single theoretical framework, satisfying key axiomatic properties:
1. **Local Accuracy**: The sum of the feature attributions equals the difference between the model output and the expected model output (base value).
2. **Missingness**: Features with a value of zero (or missing) in the original input receive no attribution, provided they do not affect the prediction when absent.
3. **Consistency**: If a model changes such that the marginal contribution of a feature increases or stays the same regardless of other features, its attribution value cannot decrease.

The calculation of exact Shapley values requires evaluating the model across all possible subsets of features, which computational complexity scales exponentially ($2^F$ where $F$ is the number of features). Consequently, practical implementations of SHAP rely on approximations, such as **TreeSHAP** (optimized for tree-based ensemble models like XGBoost, LightGBM, and Random Forest) and **KernelSHAP** (a model-agnostic approximation method that builds upon LIME).

---

### 4. Code Example

Below is a concise and well-commented Python code snippet demonstrating how to train a simple machine learning model and generate both LIME and SHAP explanations for local predictions.

```python
import xgboost as xgb
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Load dataset and split into training and testing sets
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# Train a complex black-box model (XGBoost Classifier)
model = xgb.XGBClassifier(random_state=42)
model.fit(X_train, y_train)

# 1. Generate SHAP Explanations
# Initialize the TreeExplainer for tree-based models
explainer_shap = shap.TreeExplainer(model)
shap_values = explainer_shap(X_test)

# Calculate SHAP values for the first instance in the test set
print("SHAP values calculated for the first test instance.")

# 2. Generate LIME Explanations
# Initialize the LimeTabularExplainer for tabular data
explainer_lime = LimeTabularExplainer(
    training_data=X_train,
    feature_names=data.feature_names,
    class_names=data.target_names,
    mode="classification",
    random_state=42,
)

# Explain the prediction for the first instance in the test set
exp = explainer_lime.explain_instance(
    data_row=X_test[0], predict_fn=model.predict_proba
)

print("LIME explanation generated successfully.")

(End of code example section)
```

---

### 5. Conclusion

As machine learning systems continue to proliferate across critical infrastructure and societal decision-making pipelines, the imperative for transparency becomes paramount. **Explainable AI** is no longer an optional feature but a foundational requirement for ethical, safe, and robust model deployment. **LIME** and **SHAP** serve as pillars within this domain, offering powerful mechanisms to demystify complex predictions. 

While **LIME** provides a computationally efficient, purely model-agnostic approach by locally approximating the decision boundary, **SHAP** offers a mathematically rigorous foundation grounded in cooperative game theory, ensuring consistency and local accuracy. Understanding the theoretical underpinnings and practical execution of both frameworks equips data scientists and researchers with the necessary tools to validate models, debug failures, and build trust with end users.

---
<br>

<a name="türkçe-içerik"></a>
## Açıklanabilir Yapay Zeka (XAI): SHAP ve LIME Değerleri

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Açıklanabilir Yapay Zekanın Teorik Temelleri](#2-açıklanabilir-yapay-zekanın-teorik-temelleri)
- [3. SHAP ve LIME Metodolojileri](#3-shap-ve-lime-metodolojileri)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

### 1. Giriş

**Yapay Zeka (AI)** ve **Makine Öğrenimi (ML)** çağdaş ekosisteminde; derin sinir ağları, topluluk tabanlı ağaç yöntemleri (ensemble tree methods) ve büyük dil modelleri gibi yüksek karmaşıklığa sahip modellerin kullanımı, benzeri görülmemiş bir tahmin doğruluğu sağlamıştır. Bununla birlikte, bu üstün performans sıklıkla **yorumlanabilirlik (interpretability)** pahasına elde edilmektedir. Bu karmaşık mimariler genellikle **kara kutu modeller (black-box models)** olarak nitelendirilir; bu durum, modellerin iç mekanizmalarının ve karar alma yollarının insan operatörler için belirsizliğini koruduğu anlamına gelir.

Kara kutu modellerin şeffaf olmaması; sağlık, finans, hukuk sistemleri ve otonom sürüş gibi yüksek riskli alanlarda önemli riskler barındırmaktadır. Bu sektörlerde, bir modelin *neden* belirli bir sonuca ulaştığını anlamak, tahminin kendisi kadar önemlidir. **Açıklanabilir Yapay Zeka (Explainable AI - XAI)**, bu boşluğu doldurmak için kritik bir paradigma olarak ortaya çıkmakta; makine öğrenimi modellerini şeffaf, hesap verebilir ve insan paydaşlar için anlaşılır kılmayı amaçlamaktadır. XAI alanındaki en belirgin iki çerçeve **SHAP (SHapley Additive exPlanations)** ve **LIME (Local Interpretable Model-agnostic Explanations)** yöntemleridir. Bu belge, bu metodolojilerin teorik temellerini, pratik uygulamalarını ve uygulama detaylarını açıklayan akademik ve teknik bir genel bakış sunmaktadır.

---

### 2. Açıklanabilir Yapay Zekanın Teorik Temelleri

**Açıklanabilir Yapay Zeka**'nın temel amacı, bir makine öğrenimi modelinin tahminleri ve davranışları için insan tarafından anlaşılabilir açıklamalar üreten yöntemler oluşturmaktır. XAI'ı bağlama oturtmak için, iki temel kavram arasındaki ayrımı yapmak gereklidir: **yorumlanabilirlik (interpretability)** ve **açıklanabilirlik (explainability)**. Yorumlanabilirlik, bir insanın bir sistem içindeki neden-sonuç ilişkisini doğası gereği kavrayabilme derecesini ifade eder. Buna karşılık açıklanabilirlik, ikincil bir mekanizmanın kapalı bir modelin içsel mantığını netleştirme konusundaki sonradan (post-hoc) kazanılan kapasitesini ifade eder.

XAI metodolojileri genellikle iki farklı boyutta sınıflandırılır:
1. **Küresel ve Yerel Açıklamalar (Global vs. Local Explanations)**: **Küresel açıklamalar**, modelin tüm girdi uzayı boyunca tüm mantığını ve davranışını açıklamaya çalışarak farklı özelliklerin genel sonuçlara nasıl katkıda bulunduğunu haritalandırır. **Yerel açıklamalar** ise tek bir tahmine odaklanarak modelin belirli bir örnek için neden belirli bir karar verdiğini açıklar.
2. **Model-Bağımlı ve Modelden Bağımsız Yaklaşımlar (Model-Specific vs. Model-Agnostic)**: **Model-bağımlı yaklaşımlar**, belirli bir algoritmanın iç mimarisine dayanır (örneğin doğrusal regresyondaki katsayılar veya karar ağaçlarındaki bölünme kriterleri). **Modelden bağımsız yaklaşımlar** ise öngörücü modeli değiştirilemez bir kara kutu olarak ele alır ve iç ağırlıklar veya yapılar hakkında bilgi gerektirmeden girdileri ve çıktıları analiz eder. Hem SHAP hem de LIME öncelikle modelden bağımsız yerel açıklama çerçeveleri olarak işlev görür, ancak SHAP küresel yorumlama için de uzantılara sahiptir.

---

### 3. SHAP and LIME Metodolojileri

#### LIME (Local Interpretable Model-agnostic Explanations)
Ribeiro, Singh ve Guestrin (2016) tarafından tanıtılan **LIME**, karmaşık bir küresel model oldukça doğrusal olmayan ve karmaşık olsa da, belirli bir tahminin hemen yakınında daha basit, yorumlanabilir bir model (seyrek doğrusal regresyon modeli veya karar ağacı gibi) ile yaklaşım yapılabileceği öncülü üzerine kurulmuştur.

LIME'ın algoritmik prosedürü şu adımları içerir:
1. **Pertürbasyon (Bozunum)**: Açıklanacak belirli bir örnek göz önüne alındığında LIME, örneğin özellik değerlerini bozarak (örneğin bir görüntüdeki pikselleri açıp kapatarak veya bir metindeki kelimeleri değiştirerek) yeni bir veri seti oluşturur.
2. **Tahmin**: Karmaşık kara kutu modeli, tüm bozulmuş örnekleri değerlendirerek karşılık gelen tahminleri üretir.
3. **Ağırlıklandırma**: LIME, bozulmuş örnekler ile orijinal örnek arasındaki mesafeyi hesaplar ve bir çekirdek fonksiyonu (üstel düzleştirme çekirdeği gibi) kullanarak yakınlık ağırlıkları atar.
4. **Vekil Model Eğitimi**: Yorumlanabilir bir vekil model (örneğin Ridge regresyon), ağırlıklandırılmış pertürbasyon veri seti üzerinde eğitilir. Bu vekil modelin katsayıları yerel açıklama görevi görür ve hangi özelliklerin belirli bir tahmini yönlendirdiğini gösterir.

Matematiksel olarak LIME şu amaç fonksiyonunu optimize eder:
$$\xi(x) = \arg\min_{g \in G} \mathcal{L}(f, g, \pi_x) + \Omega(g)$$
Burada $f$ orijinal kara kutu modelini, $g$ model sınıfı $G$'den seçilen yorumlanabilir vekil modeli, $\mathcal{L}$ yakınlık ölçüsü $\pi_x$ ile tanımlanan yerellik içinde $f$'ye yaklaşmada $g$'nin sadakatsizlik ölçüsünü ve $\Omega(g)$ vekil modelin karmaşıklık ölçüsünü temsil eder.

#### SHAP (SHapley Additive exPlanations)
Lundberg ve Lee (2017) tarafından geliştirilen **SHAP**, teorik temelini işbirlikçi oyun teorisine (cooperative game theory) dayandırır ve özellikle **Shapley değerlerini** kullanır. Shapley değerleri, potansiyel tüm özellik koalisyonları üzerindeki marjinal katkılarına dayanarak ödemenin (model tahmini) oyuncular (girdi özellikleri) arasında nasıl dağıtılacağını belirleyen adil atıf için titiz bir matematiksel yaklaşım sunar.

SHAP, mevcut çeşitli eklemeli özellik atama yöntemlerini tek bir teorik çerçeve altında birleştirir ve temel aksiyomatik özellikleri karşılar:
1. **Yerel Doğruluk (Local Accuracy)**: Özellik atamalarının toplamı, model çıktısı ile beklenen model çıktısı (taban değer) arasındaki farka eşittir.
2. **Eksiklik (Missingness)**: Orijinal girdide değeri sıfır (veya eksik) olan özellikler, yokluklarında tahmini etkilemedikleri sürece hiçbir atıf almazlar.
3. **Tutarlılık (Consistency)**: Bir model, diğer özelliklerden bağımsız olarak bir özelliğin marjinal katkısının arttığı veya aynı kaldığı şekilde değişirse, atıf değeri azalamaz.

Kesin Shapley değerlerinin hesaplanması, modelin tüm olası özellik alt kümeleri üzerinde değerlendirilmesini gerektirir ki bu da hesaplama karmaşıklığının üssel olarak ($2^F$, burada $F$ özellik sayısıdır) artmasına neden olur. Sonuç olarak, SHAP'ın pratik uygulamaları, **TreeSHAP** (XGBoost, LightGBM ve Random Forest gibi ağaç tabanlı topluluk modelleri için optimize edilmiştir) ve **KernelSHAP** (LIME üzerine inşa edilen modelden bağımsız bir yaklaşım yöntemi) gibi yaklaşımlara dayanır.

---

### 4. Kod Örneği

Aşağıda, basit bir makine öğrenimi modelinin nasıl eğitileceğini ve yerel tahminler için hem LIME hem de SHAP açıklamalarının nasıl oluşturulacağını gösteren kısa ve iyi yorumlanmış bir Python kod snippet'i bulunmaktadır.

```python
import xgboost as xgb
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# Veri setini yükleme ve eğitim/test setlerine ayırma
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42
)

# Karmaşık bir kara kutu modeli eğitme (XGBoost Sınıflandırıcı)
model = xgb.XGBClassifier(random_state=42)
model.fit(X_train, y_train)

# 1. SHAP Açıklamaları Oluşturma
# Ağaç tabanlı modeller için TreeExplainer'ı başlatma
explainer_shap = shap.TreeExplainer(model)
shap_values = explainer_shap(X_test)

# Test setindeki ilk örnek için SHAP değerlerini hesaplama
print("İlk test örneği için SHAP değerleri hesaplandı.")

# 2. LIME Açıklamaları Oluşturma
# Tabular veriler için LimeTabularExplainer'ı başlatma
explainer_lime = LimeTabularExplainer(
    training_data=X_train,
    feature_names=data.feature_names,
    class_names=data.target_names,
    mode="classification",
    random_state=42,
)

# Test setindeki ilk örnek için tahmini açıklama
exp = explainer_lime.explain_instance(
    data_row=X_test[0], predict_fn=model.predict_proba
)

print("LIME açıklaması başarıyla oluşturuldu.")

(Kod örneği bölümünün sonu)
```

---

### 5. Sonuç

Makine öğrenimi sistemleri kritik altyapılarda ve toplumsal karar alma süreçlerinde yaygınlaşmaya devam ettikçe, şeffaflık zorunluluğu en üst düzey öncelik haline gelmektedir. **Açıklanabilir Yapay Zeka**, etik, güvenli ve dayanıklı model dağıtımı için artık isteğe bağlı bir özellik değil, temel bir gereksinimdir. **LIME** ve **SHAP**, karmaşık tahminleri anlaşılır kılmak için güçlü mekanizmalar sunarak bu alandaki sütunlar olarak hizmet vermektedir.

**LIME**, karar sınırına yerel olarak yaklaşarak hesaplama açısından verimli, tamamen modelden bağımsız bir yaklaşım sağlarken; **SHAP**, işbirlikçi oyun teorisine dayanan ve tutarlılık ile yerel doğruluğu garanti eden matematiksel olarak titiz bir temel sunar. Her iki çerçevenin teorik temellerini ve pratik yürütülmesini anlamak, veri bilimcilere ve araştırmacılara modelleri doğrulamak, hatalarda hata ayıklamak ve son kullanıcılarla güven inşa etmek için gerekli araçları sağlar.










