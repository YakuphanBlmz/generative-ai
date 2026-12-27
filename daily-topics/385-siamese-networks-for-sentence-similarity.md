# Siamese Networks for Sentence Similarity

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations](#2-theoretical-foundations)
- [3. Architecture and Optimization](#3-architecture-and-optimization)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction

In the domain of **Natural Language Processing (NLP)** and **Generative AI**, determining the semantic relatedness between textual sequences is a fundamental task. Traditional approaches often rely on sparse representations, such as Term Frequency-Inverse Document Frequency (TF-IDF) or lexical overlap metrics like BLEU and ROUGE, which fail to capture deep contextual and semantic nuances. **Siamese Neural Networks (SNNs)** have emerged as a robust paradigm for addressing this limitation. By leveraging shared-weight network architectures, Siamese networks project variable-length textual inputs into a dense, continuous vector space where semantic similarity can be efficiently computed using geometric distance metrics.

### 2. Theoretical Foundations

A **Siamese Network** consists of two or more identical subnetworks that share the exact same parameters and weight configurations. When applied to sentence similarity, the architecture processes two distinct sentences, denoted as $S_1$ and $S_2$, through the same underlying encoder (e.g., a Transformer-based model or a Recurrent Neural Network). This dual-pathway processing yields two dense embedding vectors, $u$ and $v$, representing the semantic features of the respective input sentences.

The core objective of this mapping is to ensure that semantically equivalent or highly related sentences are projected closely together in the latent vector space, while dissimilar sentences are pushed apart. To quantify this relationship, distance or similarity metrics such as **Cosine Similarity**, **Euclidean Distance**, or **Manhattan Distance** are applied to the resulting embeddings. Mathematically, the cosine similarity $\cos(\theta)$ is defined as:

$$\cos(\theta) = \frac{u \cdot v}{\|u\| \|v\|}$$

### 3. Architecture and Optimization

The optimization of Siamese Networks for sentence similarity relies heavily on metric learning objectives, such as **Contrastive Loss** or **Triplet Loss**. Unlike standard classification tasks that utilize categorical cross-entropy, metric learning directly optimizes the distance metric in the embedding space.

During training, the shared encoder is updated via backpropagation based on the error computed by the loss function. In the context of sentence pairs labeled with continuous similarity scores (ranging from 0 to 1), **Mean Squared Error (MSE)** or **Cosine Embedding Loss** is frequently employed. State-of-the-art frameworks, such as Sentence-Transformers (SBERT), extend this architecture by pooling the output of transformer models and applying Siamese/Triplet loss objectives to produce highly robust sentence embeddings suitable for clustering, semantic search, and retrieval-augmented generation (RAG) pipelines.

### 4. Code Example

```python
import torch
from torch import nn
from torch.nn.functional import cosine_similarity

class SimpleSiameseSentenceEncoder(nn.Module):
    """
    A simplified Siamese network architecture using an embedding layer 
    and a shared linear transformation to compute sentence similarity.
    """
    def __init__(self, vocab_size, embedding_dim):
        super(SimpleSiameseSentenceEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.shared_fc = nn.Linear(embedding_dim, embedding_dim)

    def forward_once(self, x):
        embedded = self.embedding(x)
        # Mean pooling across the sequence dimension
        pooled = torch.mean(embedded, dim=1)
        return torch.relu(self.shared_fc(pooled))

    def forward(self, sentence1, sentence2):
        # Process both sentences through the identical shared network
        output1 = self.forward_once(sentence1)
        output2 = self.forward_once(sentence2)
        
        # Compute cosine similarity between the two sentence embeddings
        similarity = cosine_similarity(output1, output2)
        return similarity

(End of code example section)
```

### 5. Conclusion

Siamese Networks provide an elegant and computationally efficient framework for measuring sentence similarity within modern Generative AI and NLP systems. By utilizing shared weights and specialized metric learning objectives, these architectures transform complex textual inputs into semantically rich vector spaces. This capability underpins advanced applications ranging from semantic textual similarity (STS) benchmarks to massive-scale information retrieval and sophisticated document clustering tasks.

---
<br>

<a name="türkçe-içerik"></a>
## Siamese Ağları ile Cümle Benzerliği

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Teorik Temeller](#2-teorik-temeller)
- [3. Mimari ve Optimizasyon](#3-mimari-ve-optimizasyon)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

### 1. Giriş

**Doğal Dil İşleme (NLP)** ve **Üretken Yapay Zeka (Generative AI)** alanlarında, metinsel diziler arasındaki anlamsal ilişkileri belirlemek temel bir görevdir. Geleneksel yaklaşımlar genellikle Terim Frekansı-Ters Belge Frekansı (TF-IDF) gibi seyrek temsile dayalı yöntemlere veya BLEU ve ROUGE gibi yüzeysel örtüşme metriklerine dayanır; ancak bunlar derin bağlamsal ve anlamsal incelikleri yakalamakta yetersiz kalır. **Siamese Sinir Ağları (SNNs)**, bu sınırlamayı aşmak için güçlü bir paradigma olarak ortaya çıkmıştır. Ağırlıkları paylaşan ağ mimarilerinden yararlanan Siamese ağları, değişken uzunluktaki metinsel girdileri, anlamsal benzerliğin geometrik mesafe metrikleri kullanılarak verimli bir şekilde hesaplanabileceği yoğun, sürekli bir vektör uzayına projeksiyon eder.

### 2. Teorik Temeller

Bir **Siamese Ağı**, tam olarak aynı parametreleri ve ağırlık konfigürasyonlarını paylaşan iki veya daha fazla özdeş alt ağdan oluşur. Cümle benzerliği için uygulandığında mimari, $S_1$ ve $S_2$ olarak belirtilen iki farklı cümleyi aynı temel kodlayıcı (örneğin, Transformer tabanlı bir model veya Yinelenen Sinir Ağı) aracılığıyla işler. Bu ikili yol işleme süreci, ilgili giriş cümlelerinin anlamsal özelliklerini temsil eden iki yoğun gömme (embedding) vektörü, $u$ ve $v$, üretir.

Bu eşlemenin temel amacı, anlamsal olarak eşdeğer veya yüksek derecede ilişkili cümlelerin gizli vektör uzayında birbirine yakın projeksiyon edilmesini sağlamak, benzer olmayan cümlelerin ise birbirinden uzaklaştırılmasını garantilemektir. Bu ilişkiyi sayısal olarak ifade etmek için **Kosinüs Benzerliği (Cosine Similarity)**, **Öklid Mesafesi (Euclidean Distance)** veya **Manhattan Mesafesi** gibi mesafe veya benzerlik metrikleri elde edilen gömmelere uygulanır. Matematiksel olarak kosinüs benzerliği $\cos(\theta)$ şu şekilde tanımlanır:

$$\cos(\theta) = \frac{u \cdot v}{\|u\| \|v\|}$$

### 3. Mimari ve Optimizasyon

Cümle benzerliği için Siamese Ağlarının optimizasyonu, **Karşılaştırmalı Kayıp (Contrastive Loss)** veya **Üçlü Kayıp (Triplet Loss)** gibi metrik öğrenme hedeflerine büyük ölçüde dayanır. Kategorik çapraz entropi kullanan standart sınıflandırma görevlerinin aksine, metrik öğrenme, gömme uzayındaki mesafe metriğini doğrudan optimize eder.

Eğitim sırasında, paylaşımcı kodlayıcı, kayıp fonksiyonu tarafından hesaplanan hata temel alınarak geri yayılım (backpropagation) yoluyla güncellenir. Sürekli benzerlik puanlarıyla (0 ile 1 arasında değişen) etiketlenmiş cümle çiftleri bağlamında, **Ortalama Kare Hatası (MSE)** veya **Kosinüs Gömme Kaybı (Cosine Embedding Loss)** sıklıkla kullanılmaktadır. Sentence-Transformers (SBERT) gibi son teknoloji çerçeveler, transformer modellerinin çıktısını havuzlayarak ve kümeleme, anlamsal arama ile bilgi erişimi artırılmış üretim (RAG) boru hatları için son derece dayanıklı cümle gömmeleri üretmek amacıyla Siamese/Triplet kayıp hedeflerini uygulayarak bu mimariyi genişletmektedir.

### 4. Kod Örneği

```python
import torch
from torch import nn
from torch.nn.functional import cosine_similarity

class SimpleSiameseSentenceEncoder(nn.Module):
    """
    Cümle benzerliğini hesaplamak için gömme katmanı ve paylaşılan 
    doğrusal dönüşüm kullanan basitleştirilmiş bir Siamese ağ mimarisi.
    """
    def __init__(self, vocab_size, embedding_dim):
        super(SimpleSiameseSentenceEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.shared_fc = nn.Linear(embedding_dim, embedding_dim)

    def forward_once(self, x):
        embedded = self.embedding(x)
        # Dizi boyutu boyunca ortalama havuzlama (mean pooling)
        pooled = torch.mean(embedded, dim=1)
        return torch.relu(self.shared_fc(pooled))

    def forward(self, sentence1, sentence2):
        # Her iki cümleyi de aynı paylaşılan ağ üzerinden geçir
        output1 = self.forward_once(sentence1)
        output2 = self.forward_once(sentence2)
        
        # İki cümle gömmesi arasındaki kosinüs benzerliğini hesapla
        similarity = cosine_similarity(output1, output2)
        return similarity

(Kod örneği bölümünün sonu)
```

### 5. Sonuç

Siamese Ağları, modern Üretken Yapay Zeka ve NLP sistemleri içinde cümle benzerliğini ölçmek için zarif ve hesaplama açısından verimli bir çerçeve sağlar. Paylaşılan ağırlıkları ve özelleştirilmiş metrik öğrenme hedeflerini kullanarak bu mimariler, karmaşık metinsel girdileri anlamsal açıdan zengin vektör uzaylarına dönüştürür. Bu yetenek; anlamsal metinsel benzerlik (STS) kıyaslamalarından devasa ölçekli bilgi erişimine ve gelişmiş belge kümeleme görevlerine kadar uzanan ileri düzey uygulamaların temelini oluşturur.




