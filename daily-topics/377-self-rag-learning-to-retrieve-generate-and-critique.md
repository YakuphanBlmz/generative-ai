# Self-RAG: Learning to Retrieve, Generate, and Critique

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations of Self-RAG](#2-theoretical-foundations-of-self-rag)
- [3. Architecture and Operational Mechanism](#3-architecture-and-operational-mechanism)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction
Large Language Models (LLMs) often suffer from hallucinations and factual inaccuracies due to the static nature of their parametric memory. While traditional **Retrieval-Augmented Generation (RAG)** frameworks mitigate this by injecting retrieved documents into the generation pipeline, they routinely retrieve documents indiscriminately. This often degrades generation quality when retrieval is unnecessary or when retrieved passages are irrelevant. To address these limitations, **Self-RAG (Self-Reflective Retrieval-Augmented Generation)** introduces an adaptive framework where the model learns to dynamically decide when to retrieve, critique its own generated text, and evaluate the relevance and factual accuracy of retrieved information in real-time.

### 2. Theoretical Foundations of Self-RAG
Self-RAG fundamentally reformulates the text generation process by training an LLM to generate special **reflection tokens** alongside standard textual tokens. These reflection tokens act as explicit control signals that guide the model's behavior during inference. The framework relies on three core critical evaluations:
1. **Retrieval Necessity:** Determining whether external knowledge is required to accurately respond to a given prompt.
2. **Relevance Evaluation:** Assessing whether a retrieved passage contains information pertinent to the query.
3. **Factual and Complete Critique:** Evaluating whether the generated output is fully supported by the retrieved context and whether it thoroughly addresses the prompt without introducing unsupported claims.

By optimizing these objectives through supervised training and reinforcement learning, Self-RAG achieves a superior balance between parametric creativity and non-parametric factuality.

### 3. Architecture and Operational Mechanism
The architecture of Self-RAG consists of a critic model and a generator model, which are typically unified within a single fine-tuned LLM. During inference, the model operates iteratively. Given a prompt, it first evaluates if retrieval is needed. If retrieval is triggered, multiple retrieved passages are evaluated independently. The model then generates text segments interleaved with critique tokens, scoring alternative generation paths using a weighted sum of reward functions. This allows the system to prune subpar generation paths early, ensuring that the final output maintains high fidelity, relevance, and utility.

### 4. Code Example
```python
class SelfRAGSimulator:
    """
    A conceptual simulation of the Self-RAG decision-making process,
    evaluating retrieval necessity and output critique tokens.
    """
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate_retrieval_need(self, prompt: str) -> bool:
        # Determine if external knowledge is required based on prompt complexity
        complex_keywords = ["latest", "statistics", "recent", "historical fact"]
        needs_retrieval = any(keyword in prompt.lower() for keyword in complex_keywords)
        return needs_retrieval

    def critique_generation(self, passage: str, generated_response: str) -> str:
        # Simulate reflection token assignment for relevance and support
        is_relevant = len(passage) > 10 and len(generated_response) > 5
        if is_relevant:
            return "[Fully Supported]"
        return "[Contradictory]"

# Execution of the simulation
simulator = SelfRAGSimulator()
prompt_text = "Provide the latest statistics on quantum computing advancements."
if simulator.evaluate_retrieval_need(prompt_text):
    retrieved_context = "Quantum processors achieved a new milestone in error correction last month."
    critique = simulator.critique_generation(retrieved_context, "Processors improved error correction.")
    print(f"Action: Retrieve | Critique Token: {critique}")

(End of code example section)
```

### 5. Conclusion
Self-RAG represents a significant paradigm shift in **Retrieval-Augmented Generation** by endowing language models with self-reflective capabilities. Through the strategic use of reflection tokens, the model dynamically adapts its retrieval behavior and critically assesses its own outputs for factual consistency and relevance. This methodology not only reduces hallucinations and computational overhead caused by unnecessary retrievals but also establishes a robust foundation for building highly reliable and transparent AI systems.

---
<br>

<a name="türkçe-içerik"></a>
## Self-RAG: Retrieval, Generation, and Critique Öğrenme

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Self-RAG'in Teorik Temelleri](#2-self-ragin-teorik-temelleri)
- [3. Mimari ve İşletim Mekanizması](#3-mimari-ve-isletim-mekanizmasi)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

### 1. Giriş
Büyük Dil Modelleri (LLM'ler), parametrik hafızalarının statik doğası nedeniyle genellikle halüsinasyonlara ve olgusal yanlışlıklara açıktır. Geleneksel **Bilgi Temelli Üretim (RAG)** çerçeveleri, alınan belgeleri üretim boru hattına dahil ederek bunu hafifletse de, belgeleri genellikle ayrım gözetmeksizin çeker. Bu durum, bilgi çekme işleminin gereksiz olduğu veya alınan pasajların ilgisiz olduğu durumlarda üretim kalitesini düşürür. Bu sınırlamaları aşmak için **Self-RAG (Öz-Yansıtmalı Bilgi Temelli Üretim)**, modelin ne zaman bilgi çekeceğini dinamik olarak kararlaştırmayı, kendi ürettiği metni eleştirmeyi ve alınan bilgilerin ilgisini ve olgusal doğruluğunu gerçek zamanlı olarak değerlendirmeyi öğrendiği uyarlanabilir bir çerçeve sunar.

### 2. Self-RAG'in Teorik Temelleri
Self-RAG, standart metin belirteçlerinin (token) yanı sıra özel **yansıtma belirteçleri (reflection tokens)** üretecek şekilde bir LLM'yi eğiterek metin üretim sürecini kökten yeniden yapılandırır. Bu yansıtma belirteçleri, modelin çıkarım sırasındaki davranışını yönlendiren açık kontrol sinyalleri görevi görür. Çerçeve, üç temel eleştirel değerlendirmeye dayanır:
1. **Bilgi Çekme Gereksinimi:** Belirli bir isteme doğru bir şekilde yanıt vermek için harici bilgiye gerek olup olmadığını belirleme.
2. **İlgililik Değerlendirmesi:** Alınan bir pasajın sorguyla ilgili bilgiler içerip içermediğini değerlendirme.
3. **Olgusal ve Eksiksiz Eleştiri:** Üretilen çıktının alınan bağlam tarafından tamamen desteklenip desteklenmediğini ve desteklenmeyen iddialar öne sürmeden istemi kapsamlı bir şekilde ele alıp almadığını değerlendirme.

Bu hedeflerin denetimli eğitim ve pekiştirmeli öğrenme yoluyla optimize edilmesiyle Self-RAG, parametrik yaratıcılık ile parametrik olmayan olgusallık arasında üstün bir denge kurar.

### 3. Mimari ve İşletim Mekanizması
Self-RAG'in mimarisi, genellikle tek bir ince ayarlanmış LLM içinde birleştirilen bir eleştirmen modelinden ve bir üreteç modelinden oluşur. Çıkarım sırasında model yinelemeli olarak çalışır. Bir istem verildikten önce bilgi çekmeye gerek olup olmadığını değerlendirir. Bilgi çekme tetiklenirse, birden fazla alınan pasaj bağımsız olarak değerlendirilir. Model daha sonra eleştiri belirteçleri ile iç içe geçmiş metin segmentleri üretir ve ödül fonksiyonlarının ağırlıklı toplamını kullanarak alternatif üretim yollarını puanlar. Bu, sistemin yetersiz üretim yollarını erken aşamada budamasını sağlayarak nihai çıktının yüksek doğruluk, ilgililik ve kullanışlılık korumasını sağlar.

### 4. Kod Örneği
```python
class SelfRAGSimulator:
    """
    Self-RAG karar alma sürecinin kavramsal bir simülasyonu,
    bilgi çekme gereksinimini ve çıktı eleştiri belirteçlerini değerlendirir.
    """
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def evaluate_retrieval_need(self, prompt: str) -> bool:
        # İstem karmaşıklığına göre harici bilgiye gerek olup olmadığını belirleme
        complex_keywords = ["en son", "istatistik", "güncel", "tarihi gerçek"]
        needs_retrieval = any(keyword in prompt.lower() for keyword in complex_keywords)
        return needs_retrieval

    def critique_generation(self, passage: str, generated_response: str) -> str:
        # İlgililik ve destek için yansıtma belirteci atamasını simüle etme
        is_relevant = len(passage) > 10 and len(generated_response) > 5
        if is_relevant:
            return "[Tamamen Destekleniyor]"
        return "[Çelişkili]"

# Simülasyonun yürütülmesi
simulator = SelfRAGSimulator()
prompt_text = "Kuantum bilişim gelişmelerine dair en son istatistikleri sağlayın."
if simulator.evaluate_retrieval_need(prompt_text):
    retrieved_context = "Kuantum işlemciler geçen ay hata düzeltmede yeni bir dönüm noktasına ulaştı."
    critique = simulator.critique_generation(retrieved_context, "İşlemciler hata düzeltmeyi geliştirdi.")
    print(f"Eylem: Bilgi Çek | Eleştiri Belirteci: {critique}")

(Kod örneği bölümünün sonu)
```

### 5. Sonuç
Self-RAG, dil modellerine öz-yansıtma yetenekleri kazandırarak **Bilgi Temelli Üretim** alanında önemli bir paradigma değişimini temsil eder. Yansıtma belirteçlerinin stratejik kullanımı sayesinde model, bilgi çekme davranışını dinamik olarak uyarlar ve kendi çıktılarını olgusal tutarlılık ve ilgililik açısından eleştirel bir şekilde değerlendirir. Bu metodoloji, gereksiz bilgi çekmelerden kaynaklanan halüsinasyonları ve hesaplama yükünü azaltmakla kalmaz, aynı zamanda son derece güvenilir ve şeffaf yapay zeka sistemleri oluşturmak için sağlam bir temel oluşturur.



