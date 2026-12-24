# FastText: Subword Information in Word Embeddings

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations and Subword Architecture](#2-theoretical-foundations-and-subword-architecture)
- [3. Comparative Analysis with Traditional Models](#3-comparative-analysis-with-traditional-models)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

## 1. Introduction
In the domain of **Natural Language Processing (NLP)** and **Generative AI**, **word embeddings** serve as the foundational numerical representations of semantic meaning. Traditional architectures, most notably **Word2Vec** and **Global Vectors (GloVe)**, revolutionized the field by mapping words to continuous vector spaces. However, these antecedent models treat every distinct word as an atomic unit. Consequently, they suffer from a critical vulnerability: the **Out-of-Vocabulary (OOV)** problem, and an inability to capture the internal morphological structures of words. 

Developed by Facebook's AI Research (FAIR) lab, **FastText** extends the traditional Skip-gram model by representing each word as an ordered collection of **subword units** (character n-grams). By leveraging subword information, FastText successfully computes vector representations for rare, misspelled, or entirely unseen words, marking a profound paradigm shift in sub-lexical semantic modeling.

## 2. Theoretical Foundations and Subword Architecture
The architectural core of FastText relies on the **Skip-gram** framework with a modified scoring function. In standard word embedding models, a dictionary mapping $W$ assigns a distinct vector $v_w$ to each word $w$. In contrast, FastText characterizes a word $w$ by a set of its n-grams. 

Let a word $w$ be represented as a sequence of characters. To capture morphological boundaries, special boundary symbols `<` and `>` are prefixed and suffixed to the word. For example, the word "where" with an n-gram range of $n \in [3, 4]$ would be represented by the character n-grams:
`<wh`, `whe`, `her`, `ere`, `re>`
and the complete word itself:
`<where>`

Let $G_w$ be the set of n-grams appearing in word $w$ along with the word $w$ itself. A vector representation $z_g$ is associated with each n-gram $g \in G_w$. The scoring function $s(w, c)$ mapping a word $w$ and its context $c$ is defined as the sum of the dot products of the context vector $u_c$ and the vector representations of the constituent n-grams:

$$s(w, c) = \sum_{g \in G_w} z_g^\top u_c$$

This formulation forces the model to share representations across words that share morphological roots. Consequently, morphologically rich languages—such as Turkish, Finnish, and Russian—benefit immensely from this design, as declensions and conjugations share numerous subword vectors.

## 3. Comparative Analysis with Traditional Models
When compared to **Word2Vec**, FastText exhibits superior robustness in low-frequency linguistic regimes. Word2Vec relies exclusively on frequent co-occurrence statistics within a sliding window. If a word appears infrequently in the training corpus, its gradient updates are sparse, leading to poorly estimated vector representations. Furthermore, if a token is completely absent from the training vocabulary, Word2Vec fails entirely to assign a meaningful vector.

FastText bypasses this limitation. Even if a specific word is absent from the vocabulary, its constituent n-grams are almost certainly present in other contexts. By aggregating the vectors of these known subwords, FastText generates a robust vector for the unseen word. This capability is paramount in downstream generative pipelines, machine translation engines, and large language model preprocessing steps where vocabulary coverage directly dictates performance.

## 4. Code Example
```python
import gensim
from gensim.models import FastText

# Define a small corpus of sentences for training
sentences = [
    ["generative", "artificial", "intelligence", "models"],
    ["generative", "models", "produce", "novel", "text"],
    ["artificial", "neural", "networks", "learn", "representations"]
]

# Train a FastText model using Gensim
# min_count=1 ensures low-frequency words are included
# vector_size defines the dimensionality of the embedding space
model = FastText(sentences, vector_size=100, window=3, min_count=1, epochs=10)

# Retrieve the vector representation for a known word
vector_known = model.wv["generative"]

# Retrieve the vector representation for an Out-of-Vocabulary (OOV) word
# FastText computes this by averaging the vectors of its constituent n-grams
vector_oov = model.wv["generatively"]

print("Vector shape for known word:", vector_known.shape)
print("Vector shape for OOV word:", vector_oov.shape)

(End of code example section)
```

## 5. Conclusion
FastText established a robust milestone in the evolution of **word embeddings** by bridging the gap between isolated token representations and sub-lexical morphology. By decomposing words into overlapping character n-grams, it solved the pervasive **Out-of-Vocabulary** dilemma and enhanced semantic generalization across morphologically diverse languages. Its computational efficiency and theoretical elegance ensure its continued relevance in modern natural language processing pipelines and foundational generative architectures.

---
<br>

<a name="türkçe-içerik"></a>
## FastText: Kelime Gömmelerinde Alt Kelime Bilgisi

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Teorik Temeller ve Alt Kelime Mimarisi](#2-teorik-temeller-ve-alt-kelime-mimarisi)
- [3. Geleneksel Modellerle Karşılaştırmalı Analiz](#3-geleneksel-modellerle-karşılaştırmalı-analiz)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

## 1. Giriş
**Doğal Dil İşleme (NLP)** ve **Üretken Yapay Zeka** alanında **kelime gömmeleri (word embeddings)**, anlamsal ifadenin temel sayısal temsilleri olarak hizmet eder. **Word2Vec** ve **Global Vectors (GloVe)** gibi geleneksel mimariler, kelimeleri sürekli vektör uzaylarına eşleyerek alanda devrim yaratmıştır. Ancak bu öncül modeller, her farklı kelimeyi atomik bir birim olarak ele alır. Sonuç olarak, **Kelime Dağarcığı Dışı (OOV - Out-of-Vocabulary)** problemi ve kelimelerin iç morfolojik yapılarını yakalayamama gibi kritik bir zayıflıktan muzdariptirler.

Facebook'un Yapay Zeka Araştırma (FAIR) laboratuvarı tarafından geliştirilen **FastText**, her kelimeyi sıralı bir **alt kelime birimleri (karakter n-gram'ları)** koleksiyonu olarak temsil ederek geleneksel Skip-gram modelini genişletir. Alt kelime bilgisinden yararlanan FastText, nadir, yanlış yazılmış veya tamamen görünmeyen kelimeler için vektör temsillerini başarıyla hesaplar; bu da alt sözcüksel anlamsal modellemede derin bir paradigma değişimine işaret eder.

## 2. Teorik Temeller ve Alt Kelime Mimarisi
FastText'in mimari çekirdeği, değiştirilmiş bir puanlama fonksiyonuna sahip **Skip-gram** çerçevesine dayanır. Standart kelime gömme modellerinde, bir sözlük eşlemesi $W$, her kelimeye $w$ ayrı bir vektör $v_w$ atar. Buna karşılık FastText, bir $w$ kelimesini bir n-gram kümesiyle karakterize eder.

Bir $w$ kelimesinin bir karakter dizisi olarak temsil edildiğini varsayalım. Morfolojik sınırları yakalamak için kelimenin başına ve sonuna özel sınır simgeleri `<` ve `>` eklenir. Örneğin, $n \in [3, 4]$ n-gram aralığına sahip "where" kelimesi şu karakter n-gramları ile temsil edilir:
`<wh`, `whe`, `her`, `ere`, `re>`
ve kelimenin kendisi:
`<where>`

$G_w$, $w$ kelimesinde görünen n-gramların kümesini ve kelimenin kendisini ifade etsin. $g \in G_w$ şeklindeki her n-gram ile bir $z_g$ vektör temsili ilişkilendirilir. Bir kelimeyi $w$ ve bağlamını $c$ eşleyen puanlama fonksiyonu $s(w, c)$, bağlam vektörü $u_c$ ile bileşen n-gramların vektör temsillerinin iç çarpımlarının toplamı olarak tanımlanır:

$$s(w, c) = \sum_{g \in G_w} z_g^\top u_c$$

Bu formülasyon, modeli morfolojik kökleri paylaşan kelimeler arasında temsilleri paylaşmaya zorlar. Sonuç olarak, Türkçe, Fince ve Rusça gibi morfolojik açıdan zengin diller, çekimler ve ekler birçok alt kelime vektörünü paylaştığı için bu tasarımdan son derece fayda sağlar.

## 3. Geleneksel Modellerle Karşılaştırmalı Analiz
**Word2Vec** ile karşılaştırıldığında FastText, düşük frekanslı dilsel rejimlerde üstün bir dayanıklılık sergiler. Word2Vec, kayan bir pencere içerisindeki sık birlikte ortaya çıkma istatistiklerine özel olarak dayanır. Bir kelime eğitim derleminde seyrek olarak görünüyorsa, gradyan güncellemeleri seyrek olur ve bu da zayıf tahmin edilmiş vektör temsillerine yol açar. Dahası, bir belirteç eğitim kelime dağarcığında tamamen yoksa, Word2Vec anlamlı bir vektör atamakta tamamen başarısız olur.

FastText bu sınırlamayı aşar. Belirli bir kelime kelime dağarcığında olmasa bile, bileşen n-gramları diğer bağlamlarda neredeyse kesinlikle mevcuttur. FastText, bu bilinen alt kelimelerin vektörlerini birleştirerek görünmeyen kelime için sağlam bir vektör üretir. Bu yetenek, kelime dağarcığı kapsamının doğrudan performansı belirlediği aşağı akış üretken boru hatlarında, makine çevirisi motorlarında ve büyük dil modeli ön işleme adımlarında son derece önemlidir.

## 4. Kod Örneği
```python
import gensim
from gensim.models import FastText

# Eğitim için küçük bir cümle derlemi tanımlayın
sentences = [
    ["uretken", "yapay", "zeka", "modelleri"],
    ["uretken", "modeller", "yeni", "metin", "uretir"],
    ["yapay", "sinir", "aglari", "temsilleri", "ogrenir"]
]

# Gensim kullanarak bir FastText modeli eğitin
# min_count=1, düşük frekanslı kelimelerin dahil edilmesini sağlar
# vector_size, gömme uzayının boyutluluğunu tanımlar
model = FastText(sentences, vector_size=100, window=3, min_count=1, epochs=10)

# Bilinen bir kelime için vektör temsilini al
vector_bilinen = model.wv["uretken"]

# Kelime Dağarcığı Dışı (OOV) bir kelime için vektör temsilini al
# FastText bunu, bileşen n-gramlarının vektörlerinin ortalamasını alarak hesaplar
vector_oov = model.wv["uretkenmis"]

print("Bilinen kelime icin vektor boyutu:", vector_bilinen.shape)
print("OOV kelime icin vektor boyutu:", vector_oov.shape)

(Kod örneği bölümünün sonu)
```

## 5. Sonuç
FastText, izole edilmiş belirteç temsilleri ile alt sözcüksel morfoloji arasındaki boşluğu doldurarak **kelime gömmelerinin** evriminde sağlam bir kilometre taşı oluşturmuştur. Kelimeleri örtüşen karakter n-gramlarına ayırarak, yaygın **Kelime Dağarcığı Dışı** ikilemini çözmüş ve morfolojik olarak farklı dillerde anlamsal genelleştirmeyi geliştirmiştir. Hesaplama verimliliği ve teorik zarafeti, modern doğal dil işleme boru hatlarında ve temel üretken mimarilerde kalıcı geçerliliğini garanti etmektedir.








