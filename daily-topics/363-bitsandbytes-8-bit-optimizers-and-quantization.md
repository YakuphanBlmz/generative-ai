# BitsAndBytes: 8-bit Optimizers and Quantization

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations of Quantization](#2-theoretical-foundations-of-quantization)
- [3. 8-bit Optimizers](#3-8-bit-optimizers)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

### 1. Introduction
The rapid expansion of **Large Language Models (LLMs)** has introduced significant computational challenges, primarily driven by the massive memory footprints required to store model parameters, gradients, and optimizer states. Traditional training and inference paradigms rely heavily on **32-bit floating-point (FP32)** and **16-bit floating-point (FP16 or BF16)** representations. While these standard representations maintain high numerical precision, they impose prohibitive hardware requirements, making the deployment and fine-tuning of modern architectures exceedingly difficult for researchers and engineers with limited computational resources. 

The **BitsAndBytes** library addresses these challenges by introducing robust **quantization** techniques and **8-bit optimizers**. By compressing model weights and optimizer states into lower-bit representations with minimal degradation in predictive performance, BitsAndBytes democratizes access to state-of-the-art generative AI technologies. This document provides an academic and technical overview of the theoretical underpinnings, algorithmic formulations, and practical implementation of BitsAndBytes.

### 2. Theoretical Foundations of Quantization
**Quantization** is the process of mapping a continuous or high-precision numerical representation to a discrete, lower-precision set of values. In the context of deep learning, this typically involves transforming 32-bit floating-point numbers ($\text{FP32}$) into 8-bit integers ($\text{INT8}$) or custom low-bit formats such as **FP4** and **NF4** (Normalized Float 4).

The mathematical formulation of linear quantization can be expressed as:

$$X_{quant} = \text{round}\left(\frac{X}{S}\right) - Z$$

where $X$ is the original high-precision tensor, $S$ is a scaling factor, $Z$ is the zero-point offset, and $\text{round}$ is a rounding operator. To reconstruct the dequantized value approximately, the inverse operation is applied:

$$\hat{X} = S \cdot (X_{quant} + Z)$$

BitsAndBytes extends this concept by introducing **vector-wise quantization** and **dynamic quantile quantization**. Standard uniform quantization often suffers from information loss when applied to weight matrices containing outliers. Dynamic quantile quantization addresses this by distributing quantization bins according to the empirical cumulative distribution function (CDF) of the data, ensuring that each bin contains an approximately equal number of values. This is particularly effective for weights in neural networks, which frequently exhibit a Gaussian-like distribution centered around zero.

### 3. 8-bit Optimizers
During the training or fine-tuning of deep neural models, the memory consumed by optimizer states often eclipses the memory required by the model parameters themselves. For instance, the **Adam optimizer** maintains two internal states for every model parameter: the first moment (running average of gradients) and the second moment (running average of uncentered variances). In standard **FP32** training, this requires 8 bytes of memory per parameter for the optimizer states alone, in addition to 4 bytes for the parameters and 4 bytes for the gradients.

BitsAndBytes mitigates this memory overhead by introducing **8-bit Adam** and other low-precision optimization algorithms. The core innovation lies in **block-wise quantization**. Instead of quantizing an entire tensor with a single global scale, the tensor is partitioned into smaller blocks (e.g., blocks of 2048 elements), and each block is independently quantized to 8-bit precision with its own scaling factor.

Furthermore, BitsAndBytes employs **stable embedding quantization** and mixed-precision decomposition. By maintaining a high-precision fallback (e.g., FP16 or FP32) for critical accumulations while storing bulk optimizer states in 8-bit formats, the library preserves convergence stability while drastically reducing the memory footprint. This enables researchers to fine-tune billion-parameter models on single-GPU consumer hardware without sacrificing model convergence quality.

### 4. Code Example
The following Python code snippet demonstrates how to load a pre-trained model in 8-bit precision using the `bitsandbytes` library integrated with Hugging Face `transformers`.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Configure 8-bit quantization to reduce memory footprint
quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0
)

model_id = "gpt2"

# Load the tokenizer and model with the specified quantization configuration
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)

input_text = "Generative artificial intelligence represents a paradigm shift"
inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

# Generate text using the 8-bit quantized model
outputs = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

(End of code example section)
```

### 5. 8-bit Optimizers and Quantization (EN)
In conclusion, **BitsAndBytes** represents a critical milestone in the democratization and efficiency of generative artificial intelligence. By rigorously applying **8-bit quantization** and **block-wise optimized states**, the framework successfully decouples model scale from hardware constraints. The theoretical advancements in dynamic quantile quantization and mixed-precision numerical stability ensure that compression does not come at the steep price of degradation in model accuracy. As generative models continue to expand in parameter count, foundational libraries like BitsAndBytes will remain indispensable for bridging the gap between theoretical model capacity and practical, sustainable hardware deployment.

---
<br>

<a name="türkçe-içerik"></a>
## BitsAndBytes: 8-bit Optimize Ediciler ve Nicemleme

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik
### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Nicemlemenin Teorik Temelleri](#2-nicemlemenin-teorik-temelleri)
- [3. 8-bit Optimize Ediciler](#3-8-bit-optimize-ediciler)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

### 1. Giriş
**Büyük Dil Modellerinin (LLM)** hızlı büyümesi, öncelikli olarak model parametrelerini, gradyanları ve optimize edici durumlarını (optimizer states) saklamak için gereken devasa bellek alanlarından kaynaklanan önemli hesaplama zorluklarını beraberinde getirmiştir. Geleneksel eğitim ve çıkarım paradigmaları, büyük ölçüde **32-bit kayan noktalı (FP32)** ve **16-bit kayan noktalı (FP16 veya BF16)** gösterimlere dayanır. Bu standart gösterimler yüksek sayısal hassasiyeti korurken, donanım gereksinimlerini son derece artırır; bu durum, sınırlı hesaplama kaynaklarına sahip araştırmacılar ve mühendisler için modern mimarilerin dağıtımını ve ince ayarını (fine-tuning) son derece zorlaştırır.

**BitsAndBytes** kütüphanesi, güçlü **nicemleme (quantization)** teknikleri ve **8-bit optimize ediciler** sunarak bu zorlukların üstesinden gelir. Model ağırlıklarını ve optimize edici durumlarını, tahmin performansında minimum düzeyde düşüşle daha düşük bit gösterimlerine sıkıştırarak, BitsAndBytes en son nesil yapay zeka teknolojilerine erişimi demokratikleştirir. Bu belge, BitsAndBytes kütüphanesinin teorik temellerine, algoritmik formülasyonlarına ve pratik uygulamasına akademik ve teknik bir genel bakış sunmaktadır.

### 2. Nicemlemenin Teorik Temelleri
**Nicemleme**, sürekli veya yüksek hassasiyetli bir sayısal gösterimin ayrık, daha düşük hassasiyetli bir değerler kümesine eşlenmesi sürecidir. Derin öğrenme bağlamında bu işlem genellikle 32-bit kayan noktalı sayıların ($\text{FP32}$) 8-bit tam sayılara ($\text{INT8}$) veya **FP4** ve **NF4** (Normalize Edilmiş Kayan Nokta 4) gibi özel düşük bit formatlarına dönüştürülmesini içerir.

Doğrusal nicemlemenin matematiksel formülasyonu şu şekilde ifade edilebilir:

$$X_{quant} = \text{round}\left(\frac{X}{S}\right) - Z$$

Burada $X$ orijinal yüksek hassasiyetli tensörü, $S$ bir ölçeklendirme faktörünü, $Z$ sıfır noktası kaymasını ve $\text{round}$ yuvarlama operatörünü temsil eder. Nicelenmiş değeri yaklaşık olarak yeniden oluşturmak için ters işlem uygulanır:

$$\hat{X} = S \cdot (X_{quant} + Z)$$

BitsAndBytes, bu kavramı **vektör bazlı nicemleme** ve **dinamik nicemli nicemleme (dynamic quantile quantization)** ekleyerek genişletir. Standart tekdüze nicemleme, genellikle aykırı değerler (outliers) içeren ağırlık matrislerine uygulandığında bilgi kaybına uğrar. Dinamik nicemli nicemleme, nicemleme aralıklarını verilerin ampirik kümülatif dağılım fonksiyonuna (CDF) göre dağıtarak bu sorunu çözer ve her aralığın yaklaşık olarak eşit sayıda değer içermesini sağlar. Bu, özellikle sıfır etrafında merkezlenmiş Gauss benzeri bir dağılım sergileyen sinir ağı ağırlıkları için son derece etkilidir.

### 3. 8-bit Optimize Ediciler
Derin sinir modellerinin eğitimi veya ince ayarı sırasında, optimize edici durumlarının tükettiği bellek genellikle model parametrelerinin kendileri için gereken belleği gölgede bırakır. Örneğin, **Adam optimize edici**, her model parametresi için iki dahili durum tutar: ilk moment (gradyanların hareketli ortalaması) ve ikinci moment (merkezlenmemiş varyansların hareketli ortalaması). Standart **FP32** eğitiminde bu, yalnızca optimize edici durumları için parametre başına 8 bayt bellek gerektirir; buna ek olarak parametreler için 4 bayt ve gradyanlar için 4 bayt eklenir.

BitsAndBytes, **8-bit Adam** ve diğer düşük hassasiyetli optimizasyon algoritmalarını sunarak bu bellek yükünü hafifletir. Temel yenilik, **blok tabanlı nicemlemedir**. Tüm bir tensörü tek bir global ölçekle nicemlemek yerine, tensör daha küçük bloklara (örneğin 2048 elemanlı bloklar) bölünür ve her blok kendi ölçeklendirme faktörüyle bağımsız olarak 8-bit hassasiyete nicelenir.

Dahası, BitsAndBytes **kararlı gömme nicemlemesi (stable embedding quantization)** ve karma hassasiyetli ayrıştırma kullanır. Kritik birikimler için yüksek hassasiyetli bir yedek (FP16 veya FP32 gibi) korunurken, toplu optimize edici durumları 8-bit formatlarda saklanarak kütüphane, bellek ayak izini drastik ölçüde azaltırken yakınsama kararlılığını korur. Bu, araştırmacıların model yakınsama kalitesinden ödün vermeden tek bir GPU tüketici donanımı üzerinde milyarlarca parametreli modellere ince ayar yapmasını sağlar.

### 4. Kod Örneği
Aşağıdaki Python kod parçacığı, Hugging Face `transformers` ile entegre edilmiş `bitsandbytes` kütüphanesini kullanarak önceden eğitilmiş bir modeli 8-bit hassasiyette nasıl yükleyeceğinizi gösterir.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Bellek ayak izini azaltmak için 8-bit nicemleme yapılandırması
quantization_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_threshold=6.0
)

model_id = "gpt2"

# Belirtilen nicemleme yapılandırmasıyla belirteci ve modeli yükleme
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization_config,
    device_map="auto"
)

input_text = "Üretken yapay zeka bir paradigma değişimini temsil eder"
inputs = tokenizer(input_text, return_tensors="pt").to("cuda")

# 8-bit nicelenmiş modeli kullanarak metin üretme
outputs = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))

(Kod örneği bölümünün sonu)
```

### 5. Sonuç
Sonuç olarak, **BitsAndBytes**, üretken yapay zekanın demokratikleştirilmesi ve verimliliğinde kritik bir dönüm noktasını temsil eder. **8-bit nicemleme** ve **blok tabanlı optimize edilmiş durumlar** titizlikle uygulanarak, çerçeve model ölçeğini donanım kısıtlamalarından başarıyla ayırır. Dinamik nicemli nicemleme ve karma hassasiyetli sayısal kararlılıktaki teorik gelişmeler, sıkıştırmanın model doğruluğunda büyük bir düşüş pahasına gelmemesini sağlar. Üretken modeller parametre sayısında büyümeye devam ettikçe, BitsAndBytes gibi temel kütüphaneler, teorik model kapasitesi ile pratik ve sürdürülebilir donanım dağıtımı arasındaki boşluğu kapatmak için vazgeçilmez olmaya devam edecektir.








