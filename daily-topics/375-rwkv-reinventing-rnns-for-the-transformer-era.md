# RWKV: Reinventing RNNs for the Transformer Era

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Architectural Foundations](#2-architectural-foundations)
- [3. Computational Efficiency and Scaling](#3.-computational-efficiency-and-scaling)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction

The advent of the **Transformer** architecture revolutionized the field of Generative AI, establishing **self-attention** as the de facto standard for modeling sequential data. Despite their remarkable capacity for capturing long-range dependencies and enabling massive parallelization during training, Transformers suffer from inherent computational bottlenecks. Specifically, standard attention mechanisms exhibit **quadratic time complexity** $\mathcal{O}(N^2)$ and linear memory growth with respect to sequence length. Consequently, processing extremely long contexts becomes computationally prohibitive.

To mitigate these limitations, recent research has gravitated toward reviving **Recurrent Neural Networks (RNNs)** by infusing them with modern training paradigms. Among these innovations, **RWKV (Receptivity, Weight, Key, Value)** emerges as a paramount architecture. RWKV successfully bridges the gap between the parallelizable training of Transformers and the efficient, constant-time inference of traditional RNNs. By formulating linear attention as a recurrent state, RWKV achieves linear complexity $\mathcal{O}(N)$ while maintaining competitive performance against state-of-the-art Transformer models.

---

### 2. Architectural Foundations

The core philosophy of RWKV is to decouple the training phase from the inference phase. During training, the model operates via a **WKV (Weighted Key-Value)** computational formulation that can be parallelized across the time dimension, mimicking the non-sequential training nature of Transformers. During inference, the model transitions into a pure recurrent state, eliminating the need to store a growing KV cache.

The acronym RWKV represents four primary linear projection matrices applied to the input vectors:
- **R (Receptivity):** Acts as a decay-routed gate, functioning similarly to a reset or update gate found in architectures like LSTMs or Gated Recurrent Units (GRUs).
- **W (Weight):** Represents the positional decay vector, which parameterizes the relative distance between tokens without relying on explicit sinusoidal embeddings or rotary position embeddings.
- **K (Key):** Functions analogously to the key projection in standard dot-product attention mechanisms.
- **V (Value):** Functions analogously to the value projection, carrying the information content to be aggregated.

Mathematically, the time-mixing and channel-mixing blocks operate in a linear recurrent fashion. The attention-like mechanism is computed recursively, ensuring that the hidden state size remains strictly constant regardless of the total sequence length processed thus far.

---

### 3. Computational Efficiency and Scaling

The primary architectural advantage of RWKV lies in its dual nature: it is a **parallelizable RNN**. In conventional RNNs, the sequential dependency of the hidden state $h_t = f(h_{t-1}, x_t)$ prevents parallel processing across time steps during training. RWKV circumvents this limitation by formulating the recurrent updates using a prefix-sum or associative scan operation. This allows GPUs to compute all time steps simultaneously during training.

At inference time, RWKV requires only the current token and the persistent hidden state vector. This reduces the decoding time complexity per token to $\mathcal{O}(1)$, contrasting sharply with the $\mathcal{O}(N)$ decoding complexity of Transformers that require historical KV caches. Furthermore, memory consumption remains remarkably low, enabling deployment on resource-constrained edge devices while scaling seamlessly to millions of tokens in enterprise environments.

---

### 4. Code Example

Below is a simplified conceptual implementation of the RWKV time-mixing mechanism, demonstrating how the hidden state is updated iteratively during inference.

```python
import torch
import torch.nn as nn

class SimpleRWKVInference(nn.Module):
    def __init__(self, d_model: int):
        super(SimpleRWKVInference, self).__init__()
        self.d_model = d_model
        # Linear projections for Receptivity, Key, and Value
        self.time_decay = nn.Parameter(torch.zeros(d_model))
        self.receptivity = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        """
        x: current token embedding of shape (batch_
size, d_model)
        state: historical recurrent state of shape (batch_size, d_model)
        """
        r = torch.sigmoid(self.receptivity(x))
        k = self.key(x)
        v = self.value(x)
        
        # Recurrent state update simulation
        w = torch.exp(-torch.abs(self.time_decay))
        numerator = state + k * v
        denominator = state + k
        rnn_out = numerator / (denominator + 1e-5)
        
        output = r * rnn_out
        new_state = w * state + (1 - w) * v
        
        return output, new_state

(End of code example section)
```

---

### 5. Conclusion

RWKV represents a profound paradigm shift in generative modeling, successfully challenging the absolute dominance of the Transformer architecture. By marrying the parallel training efficiency of modern deep learning hardware with the constant-memory inference of recurrent architectures, RWKV resolves the scalability wall associated with quadratic attention mechanisms. As the field of artificial intelligence continues to demand longer context windows and edge-compatible deployments, architectures like RWKV provide a highly viable, computationally elegant path forward for the next generation of foundation models.

---
<br>

<a name="türkçe-içerik"></a>
## RWKV: Transformer Dönemi İçin RNN'leri Yeniden Tasarlamak

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Mimari Temeller](#2-mimari-temeller)
- [3. Hesaplama Verimliliği ve Ölçeklenebilirlik](#3-hesaplama-verimliliği-ve-ölçeklenebilirlik)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

### 1. Giriş

**Transformer** mimarisinin ortaya çıkışı, Üretken Yapay Zeka alanında devrim yaratarak **öz-dikkat (self-attention)** mekanizmasını sıradal verileri modellemek için fiili standart haline getirmiştir. Uzun menzilli bağımlılıkları yakalama konusundaki dikkat çekici kapasitelerine ve eğitim sırasında büyük ölçüde paralelleştirmeyi mümkün kılmalarına rağmen, Transformer'lar kaçınılmaz hesaplama darboğazlarından muzdariptir. Özellikle, standart dikkat mekanizmaları, dizi uzunluğuna bağlı olarak **karesel zaman karmaşıklığı** $\mathcal{O}(N^2)$ ve doğrusal bellek artışı sergiler. Sonuç olarak, son derece uzun bağlamları işlemek hesaplamalı olarak çok maliyetli hale gelmektedir.

Bu sınırlamaları hafifletmek için son araştırmalar, **Yinelenen Sinir Ağlarını (RNN)** modern eğitim paradigmalarıyla yeniden canlandırmaya odaklanmıştır. Bu yenilikler arasında **RWKV (Receptivity, Weight, Key, Value)** öncelikli bir mimari olarak öne çıkmaktadır. RWKV, Transformer'ların paralelleştirilebilir eğitimi ile geleneksel RNN'lerin verimli, sabit zamanlı çıkarımı arasındaki boşluğu başarıyla kapatmaktadır. Doğrusal dikkati yinelemeli bir duruma dönüştüren RWKV, en son teknoloji Transformer modelleriyle rekabet edebilir performansı korurken doğrusal karmaşıklık $\mathcal{O}(N)$ elde eder.

---

### 2. Mimari Temeller

RWKV'nin temel felsefesi, eğitim aşamasını çıkarım aşamasından ayırmaktır. Eğitim sırasında model, Transformer'ların sıralı olmayan eğitim doğasını taklit eden ve zaman boyutu boyunca paralelleştirilebilen bir **WKV (Ağırlıklı Anahtar-Değer)** hesaplama formülasyonu ile çalışır. Çıkarım sırasında ise model saf bir yinelenen duruma geçer ve büyüyen bir KV önbelleği saklama ihtiyacını ortadan kaldırır.

RWKV kısaltması, girdilere uygulanan dört birincil doğrusal projeksiyon matrisini temsil eder:
- **R (Receptivity - Algılama):** LSTM'lerde veya Kapılı Yinelenen Birimlerde (GRU'lar) bulunan sıfırlama veya güncelleme kapısına benzer şekilde çalışan, bozunum yönlendirmeli bir kapı görevi görür.
- **W (Weight - Ağırlık):** Açık sinüsoidal gömmelere veya dönel konum gömmelerine dayanmadan belirteçler arasındaki göreli mesafeyi parametrelendiren konumsal bozunum vektörünü temsil eder.
- **K (Key - Anahtar):** Standart nokta çarpımı dikkat mekanizmalarındaki anahtar projeksiyonuna benzer şekilde işlev görür.
- **V (Value - Değer):** Birleştirilecek bilgi içeriğini taşıyan değer projeksiyonuna benzer şekilde işlev görür.

Matematiksel olarak, zaman-karıştırma ve kanal-karıştırma blokları doğrusal yinelenen bir biçimde çalışır. Dikkat benzeri mekanizma yinelemeli olarak hesaplanır ve bu sayede gizli durum boyutu, şimdiye kadar işlenen toplam dizi uzunluğundan bağımsız olarak kesinlikle sabit kalır.

---

### 3. Hesaplama Verimliliği ve Ölçeklenebilirlik

RWKV'nin temel mimari avantajı ikili doğasında yatar: o **paralelleştirilebilir bir RNN'dir**. Geleneksel RNN'lerde, gizli durumun sıralı bağımlılığı $h_t = f(h_{t-1}, x_t)$, eğitim sırasında zaman adımları arasında paralel işlem yapılmasını engeller. RWKV, yinelemeli güncellemeleri bir önek-toplam (prefix-sum) veya ilişkisel tarama operasyonu kullanarak formüle ederek bu sınırlamanın etrafından dolaşır. Bu, GPU'ların eğitim sırasında tüm zaman adımlarını aynı anda hesaplamasına olanak tanır.

Çıkarım zamanında RWKV yalnızca mevcut belirtece ve kalıcı gizli durum vektörüne ihtiyaç duyar. Bu, belirteç başına kod çözme zaman karmaşıklığını $\mathcal{O}(1)$ seviyesine indirerek, geçmiş KV önbellekleri gerektiren Transformer'ların $\mathcal{O}(N)$ kod çözme karmaşıklığıyla keskin bir zıtlık oluşturur. Dahası, bellek tüketimi son derece düşük kalır; bu da kaynak kısıtlı uç cihazlarda dağıtımı mümkün kılarken kurumsal ortamlarda milyonlarca belirtece sorunsuz bir şekilde ölçeklenmeyi sağlar.

---

### 4. Kod Örneği

Aşağıda, çıkarım sırasında gizli durumun yinelemeli olarak nasıl güncellendiğini gösteren, RWKV zaman-karıştırma mekanizmasının basitleştirilmiş kavramsal bir uygulaması yer almaktadır.

```python
import torch
import torch.nn as nn

class SimpleRWKVInference(nn.Module):
    def __init__(self, d_model: int):
        super(SimpleRWKVInference, self).__init__()
        self.d_model = d_model
        # Algılama, Anahtar ve Değer için doğrusal projeksiyonlar
        self.time_decay = nn.Parameter(torch.zeros(d_model))
        self.receptivity = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, state: torch.Tensor):
        """
        x: (batch_size, d_model) boyutunda mevcut belirteç gömmesi
        state: (batch_size, d_model) boyutunda geçmiş yinelenen durum
        """
        r = torch.sigmoid(self.receptivity(x))
        k = self.key(x)
        v = self.value(x)
        
        # Yinelenen durum güncelleme simülasyonu
        w = torch.exp(-torch.abs(self.time_decay))
        numerator = state + k * v
        denominator = state + k
        rnn_out = numerator / (denominator + 1e-5)
        
        output = r * rnn_out
        new_state = w * state + (1 - w) * v
        
        return output, new_state

(Kod örneği bölümünün sonu)
```

---

### 5. Sonuç

RWKV, üretken modelleme alanında derin bir paradigma değişimini temsil etmekte ve Transformer mimarisinin mutlak üstünlüğüne başarıyla meydan okumaktadır. Modern derin öğrenme donanımının paralel eğitim verimliliğini, yinelenen mimarilerin sabit bellekle çıkarım yapma özelliğiyle birleştiren RWKV, karesel dikkat mekanizmalarıyla ilişkili ölçeklenebilirlik duvarını aşmaktadır. Yapay zeka alanı daha uzun bağlam pencereleri ve uç cihazlarla uyumlu dağıtımlar talep etmeye devam ettikçe, RWKV gibi mimariler yeni nesil temel modeller için son derece uygun ve hesaplama açısından zarif bir yol sunmaktadır.







