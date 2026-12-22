# Scalar Quantization in Vector Databases

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations of Scalar Quantization](#2-theoretical-foundations-of-scalar-quantization)
- [3. Impact on Vector Retrieval and Performance](#3-impact-on-vector-retrieval-and-performance)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction
Modern **Generative AI** systems, especially those utilizing **Retrieval-Augmented Generation (RAG)**, rely extensively on **vector databases** to store and query high-dimensional dense embeddings. As datasets scale to billions of vectors, the primary computational bottlenecks shift from training to inference, specifically regarding **memory footprint** and **search latency**. High-dimensional representations, such as 1536-dimensional vectors produced by state-of-the-art language models, require substantial RAM. **Scalar Quantization (SQ)** has emerged as a fundamental compression technique designed to mitigate these hardware constraints by reducing the precision of floating-point representations without severely degrading retrieval accuracy.

### 2. Theoretical Foundations of Scalar Quantization
**Scalar Quantization** operates by mapping continuous, high-precision floating-point values (typically 32-bit floats, or `fp32`) to a discrete set of lower-precision representations, such as 8-bit integers (`int8`). Formally, given a continuous range of values $[min, max]$ within a specific vector dimension, the quantization process divides this domain into $2^b$ discrete intervals, where $b$ represents the target bit-width. 

The core transformation relies on linear scaling:
$$\text{quantized\_value} = \text{round}\left( \frac{\text{value} - min}{max - min} \times (2^b - 1) \right)$$

This transformation compresses the memory footprint of each vector component by a factor of four when transitioning from `fp32` to `int8`. Advanced implementations also utilize dynamic quantization, asymmetric bounds, and clustering-based approaches to minimize **quantization error** and preserve the relative geometric distances necessary for effective **cosine similarity** or **Euclidean distance** calculations.

### 3. Impact on Vector Retrieval and Performance
The integration of **Scalar Quantization** into **vector database** indexing mechanisms—such as **Hierarchical Navigable Small World (HNSW)** or inverted file indexes—provides profound performance advantages. By reducing memory requirements, more vectors can fit into the system cache, significantly improving cache hit rates and reducing disk I/O operations. Furthermore, modern computer architectures feature specialized hardware instructions, such as **SIMD (Single Instruction, Multiple Data)** and vector processing units, which execute low-precision integer arithmetic significantly faster than floating-point operations. Consequently, **Scalar Quantization** achieves high throughput and low latency while maintaining competitive **recall** metrics compared to uncompressed exact search.

### 4. Code Example
```python
import numpy as np

def scalar_quantize_vectors(vectors: np.ndarray, bits: int = 8):
    """
    Performs scalar quantization on a 2D numpy array of vectors from float32 to int8.
    """
    min_val = np.min(vectors)
    max_val = np.max(vectors)
    
    # Calculate the scaling factor for the target bit-width
    max_levels = (2 ** bits) - 1
    scale = max_levels / (max_val - min_val) if max_val != min_val else 1.0
    
    # Quantize the continuous values to discrete integers
    quantized = np.round((vectors - min_val) * scale).astype(np.int8)
    
    return quantized, min_val, scale

# Example usage with synthetic embedding vectors
original_vectors = np.random.uniform(-1.0, 1.0, size=(5, 128)).astype(np.float32)
quantized_vectors, min_val, scale = scalar_quantize_vectors(original_vectors)

print("Original shape:", original_vectors.shape)
print("Quantized shape:", quantized_vectors.shape)
print("Compression achieved: 4x reduction in memory footprint.")

(End of code example section)
```

### 5. Conclusion
**Scalar Quantization** is an indispensable optimization technique in the architecture of modern **vector databases**. By striking a calculated balance between memory compression, computational efficiency, and retrieval accuracy, it enables scalable deployment of **Generative AI** applications. As models generate increasingly larger embedding spaces, quantization strategies will remain at the forefront of high-performance vector search engineering.

---
<br>

<a name="türkçe-içerik"></a>
## Vektör Veritabanlarında Skaler Nicemleme

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Skaler Nicemlemenin Teorik Temelleri](#2-skaler-nicemlemenin-teorik-temelleri)
- [3. Vektör Erişimi and Performans Üzerindeki Etkisi](#3-vektör-erişimi-ve-performans-üzerindeki-etkisi)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

### 1. Giriş
Modern **Üretken Yapay Zeka** sistemleri, özellikle **Getirme Destekli Üretim (RAG)** kullananlar, yüksek boyutlu yoğun gömmeleri (embeddings) saklamak ve sorgulamak için büyük ölçüde **vektör veritabanlarına** dayanır. Veri setleri milyarlarca vektöre ulaştıkça, temel hesaplama darboğazları eğitimden çıkarak çıkarım aşamasına, özellikle de **bellek kapladığı alan (memory footprint)** ve **arama gecikmesi (search latency)** konularına kaymaktadır. En son dil modelleri tarafından üretilen 1536 boyutlu vektörler gibi yüksek boyutlu temsiller, hatırı sayılır miktarda RAM gerektirir. **Skaler Nicemleme (Scalar Quantization - SQ)**, geri alma doğruluğunu ciddi şekilde düşürmeden kayan noktalı sayı temsillerinin hassasiyetini azaltarak bu donanım kısıtlamalarını hafifletmek için tasarlanmış temel bir sıkıştırma tekniği olarak ortaya çıkmıştır.

### 2. Skaler Nicemlemenin Teorik Temelleri
**Skaler Nicemleme**, sürekli ve yüksek hassasiyetli kayan noktalı değerleri (genellikle 32-bit kayan nokta veya `fp32`), 8-bit tamsayılar (`int8`) gibi daha düşük hassasiyetli ayrı durumsal bir kümeye eşleyerek çalışır. Biçimsel olarak, belirli bir vektör boyutundaki sürekli bir $[min, max]$ aralığı göz önüne alındığında, nicemleme süreci bu alanı, hedef bit genişliğini temsil eden $b$ olmak üzere $2^b$ ayrı aralığa böler.

Temel dönüşüm doğrusal ölçeklendirmeye dayanır:
$$\text{quantized\_value} = \text{round}\left( \frac{\text{value} - min}{max - min} \times (2^b - 1) \right)$$

Bu dönüşüm, `fp32`'den `int8`'e geçiş yaparken her bir vektör bileşeninin bellekte kapladığı alanı dört kat sıkıştırır. Gelişmiş uygulamalar ayrıca **nicemleme hatasını (quantization error)** en aza indirmek ve etkin **kosinüs benzerliği** veya **Öklid mesafesi** hesaplamaları için gerekli olan göreceli geometrik mesafeleri korumak amacıyla dinamik nicemleme, asimetrik sınırlar ve kümeleme tabanlı yaklaşımlar kullanır.

### 3. Vektör Erişimi ve Performans Üzerindeki Etkisi
**Skaler Nicemleme**'nin **Hiyerarşik Gezinilebilir Küçük Dünya (HNSW)** veya ters çevrilmiş dosya indeksleri gibi **vektör veritabanı** indeksleme mekanizmalarına entegrasyonu, derinlemesine performans avantajları sağlar. Bellek gereksinimlerini azaltarak, sisteme önbelleğinde daha fazla vektör sığabilir, bu da önbellek isabet oranlarını önemli ölçüde artırır ve disk I/O işlemlerini azaltır. Dahası, modern bilgisayar mimarileri, kayan nokta işlemlerine göre düşük hassasiyetli tamsayı aritmetiğini çok daha hızlı yürüten **SIMD (Tek Komut, Çoklu Veri)** ve vektör işleme birimleri gibi özel donanım komutlarına sahiptir. Sonuç olarak, **Skaler Nicemleme**, sıkıştırılmamış tam aramalara kıyasla rekabetçi **geri çağırma (recall)** metriklerini korurken yüksek verimlilik ve düşük gecikme süresi elde eder.

### 4. Kod Örneği
```python
import numpy as np

def scalar_quantize_vectors(vectors: np.ndarray, bits: int = 8):
    """
    Vektörlerden oluşan 2 boyutlu bir numpy dizisi üzerinde float32'den int8'e 
    skaler nicemleme gerçekleştirir.
    """
    min_val = np.min(vectors)
    max_val = np.max(vectors)
    
    # Hedef bit genişliği için ölçeklendirme faktörünü hesapla
    max_levels = (2 ** bits) - 1
    scale = max_levels / (max_val - min_val) if max_val != min_val else 1.0
    
    # Sürekli değerleri ayrık tamsayılara nicemle
    quantized = np.round((vectors - min_val) * scale).astype(np.int8)
    
    return quantized, min_val, scale

# Sentetik gömme vektörleri ile örnek kullanım
original_vectors = np.random.uniform(-1.0, 1.0, size=(5, 128)).astype(np.float32)
quantized_vectors, min_val, scale = scalar_quantize_vectors(original_vectors)

print("Orijinal boyut:", original_vectors.shape)
print("Nicemlenmiş boyut:", quantized_vectors.shape)
print("Elde edilen sıkıştırma: Bellek kapladığı alanda 4 kat azalma.")

(Kod örneği bölümünün sonu)
```

### 5. Sonuç
**Skaler Nicemleme**, modern **vektör veritabanlarının** mimarisinde vazgeçilmez bir optimizasyon tekniğidir. Bellek sıkıştırma, hesaplama verimliliği ve erişim doğruluğu arasında hesaplanmış bir denge kurarak **Üretken Yapay Zeka** uygulamalarının ölçeklenebilir bir şekilde dağıtılmasını sağlar. Modeller giderek daha büyük gömme alanları üretmeye devam ettikçe, nicemleme stratejileri yüksek performanslı vektör arama mühendisliğinin ön saflarında kalmaya devam edecektir.


