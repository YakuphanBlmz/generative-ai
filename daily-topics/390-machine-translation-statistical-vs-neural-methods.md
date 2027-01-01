# Machine Translation: Statistical vs. Neural Methods

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content
### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Statistical Machine Translation](#2-statistical-machine-translation)
- [3. Neural Machine Translation](#3-neural-machine-translation)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

## 1. Introduction
Machine Translation (MT), a subfield of computational linguistics and artificial intelligence, focuses on the automated translation of text or speech from one natural language to another. Historically, the paradigm has shifted from rule-based systems to **Statistical Machine Translation (SMT)**, and subsequently to **Neural Machine Translation (NMT)**. This document provides a rigorous academic and technical comparison between SMT and NMT, examining their foundational architectures, operational mechanisms, and respective advantages and limitations within the context of Generative AI.

## 2. Statistical Machine Translation
Statistical Machine Translation relies heavily on mathematical and statistical models derived from bilingual text corpora. The core formulation of SMT is rooted in the noisy-channel model, where a target sentence $T$ is sought given a source sentence $S$. According to Bayes' theorem, the objective is to maximize the posterior probability:

$$\hat{T} = \arg\max_{T} P(T|S) = \arg\max_{T} P(S|T)P(T)$$

This formulation decouples the process into two primary components: the **translation model** $P(S|T)$, which ensures adequacy by assessing how well the target string translates the source, and the **language model** $P(T)$, which ensures fluency by evaluating the grammatical correctness of the target sentence. Despite their theoretical elegance, SMT systems struggle with long-range dependencies, out-of-vocabulary words, and the immense computational complexity required to capture phrase-level alignments without deep semantic understanding.

## 3. Neural Machine Translation
Neural Machine Translation represents a paradigm shift, replacing fragmented statistical pipelines with end-to-end deep learning architectures. Modern NMT systems predominantly utilize **Transformer** architectures based on **self-attention mechanisms**, superseding older recurrent neural networks (RNNs) and encoder-decoder frameworks. By processing entire sequences simultaneously through multi-head attention, NMT models capture complex contextual relationships and long-range syntactic dependencies across languages. The model directly parameterizes the conditional probability $P(T|S)$ using deep neural networks, optimizing all parameters jointly via gradient descent over large-scale parallel corpora. This continuous vector space representation allows NMT to generalize better to unseen phrases and produce significantly more fluent and idiomatic translations.

## 4. Code Example
```python
# A short illustrative Python snippet demonstrating a mock neural translation tokenization pipeline
from typing import List

class SimpleNMTTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.token_to_id = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def encode(self, text: str) -> List[int]:
        """Tokenize and convert text to numerical IDs for NMT ingestion."""
        tokens = text.lower().split()
        return [self.token_to_id.get(token, self.token_to_id["<unk>"]) for token in tokens]

# Example usage of the tokenizer
tokenizer = SimpleNMTTokenizer(vocab_size=10000)
source_sentence = "generative artificial intelligence"
encoded_ids = tokenizer.encode(source_sentence)
print(f"Encoded Source Tokens: {encoded_ids}")

(End of code example section)
```

## 5. Conclusion
In conclusion, while Statistical Machine Translation laid the foundational stones for data-driven linguistics by utilizing probability distributions and alignment models, Neural Machine Translation has fundamentally revolutionized the field. By leveraging continuous representations, deep neural architectures, and global attention mechanisms, NMT overcomes the inherent limitations of phrase-based SMT. It delivers superior semantic comprehension and fluency, cementing its status as the standard methodology in modern Generative AI translation tasks.

---
<br>

<a name="türkçe-içerik"></a>
## Makine Çevirisi: İstatistiki ve Sinirsel Yöntemler

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik
### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. İstatistiki Makine Çevirisi](#2-istatistiki-makine-çevirisi)
- [3. Sinirsel Makine Çevirisi](#3-sinirsel-makine-çevirisi)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

## 1. Giriş
Hesaplamalı dilbilim ve yapay zekanın bir alt alanı olan **Makine Çevirisi (MT)**, metinlerin veya konuşmaların bir doğal dilden diğerine otomatize edilmiş çevirisine odaklanır. Tarihsel süreçte paradigma, kural tabanlı sistemlerden **İstatistiki Makine Çevirisine (SMT)** ve ardından **Sinirsel Makine Çevirisine (NMT)** doğru evrilmiştir. Bu belge, SMT ve NMT'yi temel mimarileri, operasyonel mekanizmaları ve Üretken Yapay Zeka bağlamındaki avantaj ve sınırlılıkları açısından inceleyerek titiz bir akademik ve teknik karşılaştırma sunmaktadır.

## 2. İstatistiki Makine Çevirisi
İstatistiki Makine Çevirisi, iki dilli metin derlemlerinden (korpus) elde edilen matematiksel ve istatistiki modellere büyük ölçüde dayanır. SMT'nin temel formülasyonu, bir kaynak cümle $S$ verildiğinde hedef cümle $T$'nin arandığı gürültülü kanal modeline dayanır. Bayes teoremine göre amaç, sonsal olasılığı maksimize etmektir:

$$\hat{T} = \arg\max_{T} P(T|S) = \arg\max_{T} P(S|T)P(T)$$

Bu formülasyon süreci iki temel bileşene ayırır: hedef dizenin kaynağı ne kadar iyi çevirdiğini değerlendirerek yeterliliği sağlayan **çeviri modeli** $P(S|T)$ ve hedef cümlenin dilbilgisel doğruluğunu değerlendirerek akıcılığı sağlayan **dil modeli** $P(T)$. Teorik zarifliklerine rağmen SMT sistemleri, uzun mesafeli bağımlılıklar, dağarcık dışı kelimeler ve derin bir anlamsal kavrayış olmaksızın öbek düzeyindeki hizalamaları yakalamak için gereken muazzam hesaplama karmaşıklığı ile mücadelenmektedir.

## 3. Sinirsel Makine Çevirisi
Sinirsel Makine Çevirisi, parçalanmış istatistiksel boru hatlarını uçtan uca derin öğrenme mimarileriyle değiştirerek bir paradigma değişimi temsil eder. Modern NMT sistemleri, eski yinelenen sinir ağlarının (RNN) ve kodlayıcı-kod çözücü çerçevelerinin yerini alan, **öz-dikkat mekanizmalarına (self-attention)** dayanan **Transformer** mimarilerini ağırlıklı olarak kullanır. Çok kafalı dikkat (multi-head attention) aracılığıyla tüm dizileri eşzamanlı olarak işleyen NMT modelleri, diller arası karmaşık bağlamsal ilişkileri ve uzun mesafeli sözdizimsel bağımlılıkları yakalar. Model, koşullu olasılık $P(T|S)$'yi derin sinir ağları kullanarak doğrudan parametrelendirir ve büyük ölçekli paralel derlemler üzerinden gradyan inişi ile tüm parametreleri ortaklaşa optimize eder. Bu sürekli vektör uzayı temsili, NMT'nin görünmeyen öbeklere daha iyi genelleşmesine ve önemli ölçüde daha akıcı ve deyimsel çeviriler üretmesine olanak tanır.

## 4. Kod Örneği
```python
# Sinirsel makine çevirisi veri alımı için örnek bir sözcük oluşturma boru hattını gösteren kısa ve açıklayıcı Python kodu
from typing import List

class SimpleNMTTokenizer:
    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.token_to_id = {"<pad>": 0, "<unk>": 1, "<sos>": 2, "<eos>": 3}
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}

    def encode(self, text: str) -> List[int]:
        """Metni tokenize eder ve NMT girdisi için sayısal kimliklere dönüştürür."""
        tokens = text.lower().split()
        return [self.token_to_id.get(token, self.token_to_id["<unk>"]) for token in tokens]

# Belirteç oluşturucunun örnek kullanımı
tokenizer = SimpleNMTTokenizer(vocab_size=10000)
source_sentence = "generative artificial intelligence"
encoded_ids = tokenizer.encode(source_sentence)
print(f"Kodlanmış Kaynak Belirteçleri: {encoded_ids}")

(Kod örneği bölümünün sonu)
```

## 5. Sonuç
Sonuç olarak, İstatistiki Makine Çevirisi olasılık dağılımlarını ve hizalama modellerini kullanarak veriye dayalı dilbilimin temel taşlarını döşerken, Sinirsel Makine Çevirisi bu alanı kökten devrimleştirmiştir. Sürekli temsilleri, derin sinirsel mimarileri ve küresel dikkat mekanizmalarını kaldıraç olarak kullanan NMT, öbek tabanlı SMT'nin doğasında bulunan sınırlılıkların üstesinden gelmektedir. Üstün anlamsal kavrama ve akıcılık sağlayarak, modern Üretken Yapay Zeka çeviri görevlerindeki standart metodoloji statüsünü pekiştirmektedir.










