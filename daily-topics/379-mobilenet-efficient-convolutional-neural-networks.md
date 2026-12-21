# MobileNet: Efficient Convolutional Neural Networks

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content
### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Architectural Foundations](#2-architectural-foundations)
- [3. Depthwise Separable Convolutions](#3-depthwise-separable-convolutions)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

## 1. Introduction
The advent of **Deep Learning** and **Convolutional Neural Networks (CNNs)** has revolutionized the field of computer vision, achieving unprecedented levels of accuracy across various benchmark tasks. However, state-of-the-art models often require massive computational resources, high memory bandwidth, and substantial power consumption. These hardware demands render them largely impractical for deployment on resource-constrained edge devices such as smartphones, Internet of Things (IoT) sensors, and embedded systems. **MobileNet** emerges as a foundational paradigm in efficient architecture design, aiming to optimize both latency and model size without suffering catastrophic drops in predictive performance. By leveraging factorized convolutional operations, MobileNet bridges the gap between high-accuracy academic research and real-world industrial applications.

## 2. Architectural Foundations
Traditional convolutional layers simultaneously learn spatial representations and channel-wise correlations. While powerful, this joint optimization is computationally expensive, scaling quadratically with the kernel size and linearly with the number of input and output channels. **MobileNet** addresses this inefficiency by decoupling spatial filtering from feature generation. The core architectural philosophy relies on two hyper-parameters: **width multiplier** and **resolution multiplier**. The width multiplier thins the network uniformly at each layer, reducing the number of input and output channels, whereas the resolution multiplier reduces the internal representation of input images. Together, these mechanisms provide system architects with fine-grained control over the trade-off between computational cost and model accuracy.

## 3. Depthwise Separable Convolutions
The cornerstone of the MobileNet architecture is the **depthwise separable convolution**. This technique factorizes a standard convolution into two distinct operations: **depthwise convolution** and **1x1 pointwise convolution**. 

A standard convolution applies a spatial filter across all input channels simultaneously, computing a combined output. Conversely, depthwise convolution applies a single filter to each individual input channel separately. Following this spatial filtering stage, a pointwise convolution—a standard convolution with a $1 \times 1$ kernel—is employed to compute a linear combination of the depthwise output channels. This mathematical factorization drastically reduces the parameter count and computational complexity. Specifically, the reduction in computational cost is roughly a factor of $\frac{1}{N} + \frac{1}{D_k^2}$, where $N$ is the number of output channels and $D_k$ is the spatial kernel size (typically $3 \times 3$).

## 4. Code Example
```python
import tensorflow as tf
from tensorflow.keras import layers, models

def create_depthwise_separable_block(input_tensor, num_filters, stride=1):
    """
    Constructs a depthwise separable convolution block as used in MobileNet.
    Parameters:
    - input_tensor: The incoming feature map.
    - num_filters: Integer, dimensionality of the output space (i.e., the number of output filters).
    - stride: Integer, specifying the stride of the depthwise convolution.
    """
    # Depthwise Convolution
    x = layers.DepthwiseConv2D(kernel_size=(3, 3), 
                               strides=(stride, stride), 
                               padding='same', 
                               use_bias=False)(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Pointwise Convolution (1x1 Convolution)
    x = layers.Conv2D(filters=num_filters, 
                      kernel_size=(1, 1), 
                      strides=(1, 1), 
                      padding='same', 
                      use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    return x

# Example instantiation of the block
inputs = layers.Input(shape=(224, 224, 3))
output_tensor = create_depthwise_separable_block(inputs, num_filters=64, stride=2)
model = models.Model(inputs=inputs, outputs=output_tensor, name="MobileNet_Block_Example")
model.summary()

(End of code example section)
```

## 5. Conclusion
**MobileNet** represents a significant milestone in the evolution of efficient neural network design. By fundamentally rethinking how spatial and channel information are processed via **depthwise separable convolutions**, MobileNet demonstrates that high-performance computer vision tasks can be executed on resource-constrained hardware environments. The principles established by the MobileNet family—including later iterations incorporating linear bottlenecks and inverted residuals—continue to heavily influence the development of modern mobile architectures, generative AI preprocessing pipelines, and edge-AI deployments.

---
<br>

<a name="türkçe-içerik"></a>
## MobileNet: Verimli Evrişimli Sinir Ağları

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik
### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Mimari Temeller](#2-mimarî-temeller)
- [3. Derinlemesine Ayrılabilir Evrişimler](#3-derinlemesine-ayrılabilir-evrişimler)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

## 1. Giriş
**Derin Öğrenme** ve **Evrişimli Sinir Ağları (CNN)** alanındaki gelişmeler, bilgisayarlı görü disiplinini kökten değiştirmiş ve çeşitli benchmark görevlerinde benzeri görülmemiş doğruluk seviyelerine ulaşılmasını sağlamıştır. Bununla birlikte, en son teknolojiyi temsil eden bu modeller genellikle devasa hesaplama kaynaklarına, yüksek bellek bant genişliğine ve önemli ölçüde güç tüketimine ihtiyaç duyar. Bu donanım gereksinimleri, akıllı telefonlar, Nesnelerin İnterneti (IoT) sensörleri ve gömülü sistemler gibi kaynak kısıtlı uç (edge) cihazlarda konuşlandırılmalarını büyük ölçüde imkansız hale getirmektedir. **MobileNet**, tahmin performansında feci düşüşler yaşamadan hem gecikmeyi hem de model boyutunu optimize etmeyi amaçlayan, verimli mimari tasarımda temel bir paradigma olarak ortaya çıkmaktadır. Çarpanlara ayrılmış evrişimsel operasyonlardan yararlanan MobileNet, yüksek doğruluklu akademik araştırmalar ile gerçek dünyadaki endüstriyel uygulamalar arasındaki boşluğu doldurmaktadır.

## 2. Mimari Temeller
Geleneksel evrişim katmanları, mekansal temsilleri ve kanal bazlı korelasyonları eş zamanlı olarak öğrenir. Bu ortak optimizasyon güçlü olmakla birlikte, çekirdek boyutuyla karesel ve giriş-çıkış kanal sayılarıyla doğrusal olarak ölçeklenen, hesaplama açısından maliyetli bir süreçtir. **MobileNet**, mekansal filtrelemeyi özellik üretiminden ayırarak bu verimsizliği ele alır. Temel mimari felsefe iki hiper-perekretere dayanır: **genişlik çarpanı (width multiplier)** ve **çözünürlük çarpanı (resolution multiplier)**. Genişlik çarpanı, her katmanda ağı üniform biçimde incelterek giriş ve çıkış kanallarının sayısını azaltırken, çözünürlük çarpanı giriş görüntü mercancinin dahili temsilini küçültür. Bu mekanizmalar toplu olarak, sistem mimarlarına hesaplama maliyeti ile model doğruluğu arasındaki denge üzerinde hassas bir kontrol sağlar.

## 3. Derinlemesine Ayrılabilir Evrişimler
MobileNet mimarisinin temel taşı **derinlemesine ayrılabilir evrişim (depthwise separable convolution)** tekniğidir. Bu teknik, standart bir evrişimi iki ayrı operasyona faktörize eder: **derinlemesine evrişim (depthwise convolution)** ve **1x1 mertebesinde noktadan noktaya evrişim (pointwise convolution)**.

Standart bir evrişim, tüm giriş kanallarına aynı anda mekansal bir filtre uygulayarak birleştirilmiş bir çıktı hesaplar. Buna karşılık, derinlemesine evrişim her bir giriş kanalına ayrı ayrı tek bir filtre uygular. Bu mekansal filtreleme aşamasının ardından, $1 \times 1$ çekirdeğe sahip standart bir evrişim olan noktadan noktaya evrişim, derinlemesine çıktının kanallarının doğrusal bir kombinasyonunu hesaplamak için kullanılır. Bu matematiksel faktörizasyon, parametre sayısını ve hesaplama karmaşıklığını büyük ölçüde azaltır. Özellikle, hesaplama maliyetindeki azalma kabaca $\frac{1}{N} + \frac{1}{D_k^2}$ oranındadır (burada $N$ çıkış kanallarının sayısını, $D_k$ ise mekansal çekirdek boyutunu ifade eder).

## 4. Kod Örneği
```python
import tensorflow as tf
from tensorflow.keras import layers, models

def create_depthwise_separable_block(input_tensor, num_filters, stride=1):
    """
    MobileNet'te kullanılan derinlemesine ayrılabilir evrişim bloğunu oluşturur.
    Parametreler:
    - input_tensor: Gelen özellik haritası.
    - num_filters: Tam sayı, çıktı uzayının boyutu (yani çıkış filtresi sayısı).
    - stride: Tam sayı, derinlemesine evrişimin adım (stride) miktarını belirtir.
    """
    # Derinlemesine Evrişim (Depthwise Convolution)
    x = layers.DepthwiseConv2D(kernel_size=(3, 3), 
                               strides=(stride, stride), 
                               padding='same', 
                               use_bias=False)(input_tensor)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Noktadan Noktaya Evrişim (1x1 Pointwise Convolution)
    x = layers.Conv2D(filters=num_filters, 
                      kernel_size=(1, 1), 
                      strides=(1, 1), 
                      padding='same', 
                      use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    
    return x

# Bloğun örnek oluşturulması
inputs = layers.Input(shape=(224, 224, 3))
output_tensor = create_depthwise_separable_block(inputs, num_filters=64, stride=2)
model = models.Model(inputs=inputs, outputs=output_tensor, name="MobileNet_Blok_Ornegi")
model.summary()

(Kod örneği bölümünün sonu)
```

## 5. Sonuç
**MobileNet**, verimli sinir ağı tasarımının evriminde önemli bir dönüm noktasını temsil eder. Mekansal ve kanal bilgilerinin **derinlemesine ayrılabilir evrişimler** aracılığıyla nasıl işlendiğini kökten yeniden düşünerek, yüksek performanslı bilgisayarlı görü görevlerinin kaynak kısıtlı donanım ortamlarında yürütülebileceğini kanıtlamıştır. Doğrusal darboğazlar ve ters çevrilmiş artıkları içeren daha sonraki yinelemeler dahil olmak üzere MobileNet ailesi tarafından kurulan ilkeler, modern mobil mimarilerin, üretken yapay zeka ön işleme boru hatlarının ve uç (edge) yapay zeka dağıtımlarının geliştirilmesini güçlü bir şekilde etkilemeye devam etmektedir.
