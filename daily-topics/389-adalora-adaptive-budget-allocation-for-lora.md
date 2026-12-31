# AdaLoRA: Adaptive Budget Allocation for LoRA

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations](#2-theoretical-foundations)
- [3. Methodology](#3-methodology)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction

Fine-tuning massive **Large Language Models (LLMs)** has traditionally been computationally prohibitive due to the immense memory requirements associated with updating billions of model parameters. To mitigate this challenge, **Parameter-Efficient Fine-Tuning (PEFT)** methodologies have emerged as the standard paradigm for adapting pre-trained foundation models to downstream tasks. Among these, **Low-Rank Adaptation (LoRA)** has gained widespread adoption by freezing the pre-trained weight matrices and injecting trainable **rank decomposition matrices** into each layer of the neural network. 

Despite its empirical success, standard LoRA relies on a rigid, **uniform parameter budget allocation** across all layers and modules. This uniform distribution assumes that every transformer layer contributes equally to the adaptation process, an assumption that frequently leads to suboptimal parameter utilization. **AdaLoRA (Adaptive Budget Allocation for LoRA)** addresses this limitation by formalizing parameter allocation as a dynamic optimization problem, allowing the model to concentrate its parameter budget on the most critical weight matrices based on their **importance scores**.

---

### 2. Theoretical Foundations

To understand **AdaLoRA**, one must first examine the mechanics of standard LoRA. Given a pre-trained weight matrix $W_0 \in \mathbb{R}^{d \times k}$, LoRA constrains its update $\Delta W$ by factorizing it into two low-rank matrices:

$$\Delta W = B A$$

where $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$, with the **rank** $r \min(d, k)$. During fine-tuning, $W_0$ is frozen, and gradients are propagated exclusively through $A$ and $B$.

While effective, treating all layers with the exact same rank $r$ ignores the heterogeneous nature of neural networks, where different layers capture different levels of abstraction. AdaLoRA reformulates the incremental update using a **singular value decomposition (SVD)**-like parameterization:

$$\Delta W = P \Lambda Q$$

where $P$ and $Q$ are orthogonal matrices representing the left and right singular vectors, and $\Lambda$ is a diagonal matrix containing the **singular values**. By parameterizing the update in this manner, AdaLoRA can evaluate the importance of individual singular triplets and prune those that contribute minimally to the network's objective function, thereby achieving a dynamic, **non-uniform parameter allocation**.

---

### 3. Methodology

The core innovation of AdaLoRA lies in its iterative **importance-aware pruning** and budget redistribution mechanism. The algorithm proceeds through several distinct phases:

1. **Importance Estimation:** AdaLoRA computes a rigorous importance score for each singular value and its associated vectors. This score is derived from the magnitude of the parameter and its gradient, capturing both the static weight contribution and the dynamic training feedback.
2. **Budget Pruning:** Based on the computed importance scores, less critical singular values are systematically pruned. This effectively reduces the local rank of specific layers without disrupting the global parameter constraint.
3. **Parameter Redistribution:** The parameter budget reclaimed from pruned components is dynamically reallocated to layers and modules exhibiting higher importance scores, ensuring that model capacity flows toward architectural bottlenecks.
4. **Regularization:** To prevent numerical instability and maintain orthogonality in the singular matrices $P$ and $Q$, AdaLoRA incorporates a dedicated **orthogonality regularization loss**, stabilizing the training trajectory.

---

### 4. Code Example

Below is a conceptual Python implementation utilizing a PyTorch-based structure to illustrate the adaptive rank adjustment mechanism foundational to AdaLoRA.

```python
import torch
import torch.nn as nn

class AdaLoRALinearLayer(nn.Module):
    """
    Conceptual implementation of an AdaLoRA-adapted linear layer
    with dynamic singular value parameterization.
    """
    def __init__(self, in_features, out_features, initial_rank):
        super(AdaLoRALinearLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Frozen pre-trained weight matrix
        self.weight = nn.Parameter(torch.randn(out_features, in_features), requires_grad=False)
        
        # SVD-based parameterization matrices
        self.left_matrix = nn.Parameter(torch.randn(out_features, initial_rank))
        self.singular_values = nn.Parameter(torch.ones(initial_rank))
        self.right_matrix = nn.Parameter(torch.randn(initial_rank, in_features))
        
    def forward(self, x):
        # Compute the low-rank adaptation update via SVD components
        delta_w = self.left_matrix @ torch.diag(self.singular_values) @ self.right_matrix
        adapted_weight = self.weight + delta_w
        return nn.functional.linear(x, adapted_weight)

# Initialize the layer with an initial rank budget
adalora_layer = AdaLoRALinearLayer(in_features=768, out_features=768, initial_rank=16)
dummy_input = torch.randn(2, 64, 768)
output = adalora_layer(dummy_input)
print("Forward pass successful with output shape:", output.shape)

(End of code example section)
```

---

### 5. Conclusion

**AdaLoRA** represents a significant advancement in the domain of **parameter-efficient fine-tuning** for generative AI models. By moving away from static, uniform rank assignments and introducing a principled, **SVD-based importance allocation** framework, AdaLoRA maximizes the expressive capacity of constrained parameter budgets. This methodology ensures that computational resources are directed where they are mathematically proven to be most effective, resulting in enhanced model performance across diverse downstream tasks without incurring prohibitive memory overheads.

---
<br>

<a name="türkçe-içerik"></a>
## AdaLoRA: LoRA İçin Uyarlanabilir Bütçe Dağıtımı

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Teorik Temeller](#2-teorik-temeller)
- [3. Metodoloji](#3-metodoloji)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

### 1. Giriş

Devasa **Büyük Dil Modellerinin (LLM)** ince ayarının (fine-tuning) yapılması, milyarlarca model parametresinin güncellenmesiyle ilişkili devasa bellek gereksinimleri nedeniyle geleneksel olarak hesaplama açısından çok maliyetlidir. Bu zorluğu hafifletmek için, önceden eğitilmiş temel modelleri alt görevlere adapte etmek amacıyla **Parametre-Verimli İnce Ayar (PEFT)** metodolojileri standart paradigma olarak ortaya çıkmıştır. Bunlar arasında **Düşük Ranksal Adaptasyon (LoRA)**, önceden eğitilmiş ağırlık matrislerini dondurarak ve sinir ağının her katmanına eğitilebilir **rank ayrıştırma matrisleri** enjekte ederek yaygın bir benimsenme elde etmiştir.

Deneysel başarısına rağmen, standart LoRA tüm katmanlar ve modüller arasında katı, **tekdüze bir parametre bütçe dağılımına** dayanır. Bu tekdüze dağılım, her transformer katmanının adaptasyon sürecine eşit katkıda bulunduğunu varsayar; bu varsayım sıklıkla optimal olmayan parametre kullanımına yol açar. **AdaLoRA (LoRA İçin Uyarlanabilir Bütçe Dağıtımı)**, parametre dağılımını dinamik bir optimizasyon problemi olarak resmileştirerek bu sınırlamayı ele alır ve modelin parametre bütçesini **önem puanlarına** dayalı olarak en kritik ağırlık matrislerinde yoğunlaştırmasına olanak tanır.

---

### 2. Teorik Temeller

**AdaLoRA**'yı anlamak için öncelikle standart LoRA'nın mekaniği incelenmelidir. Önceden eğitilmiş bir $W_0 \in \mathbb{R}^{d \times k}$ ağırlık matrisi verildiğinde, LoRA $\Delta W$ güncellenmesini iki düşük ranklı matrise faktörize ederek kısıtlar:

$$\Delta W = B A$$

burada $B \in \mathbb{R}^{d \times r}$ ve $A \in \mathbb{R}^{r \times k}$ olup, **rank** $r \min(d, k)$ koşulunu sağlar. İnce ayar sırasında $W_0$ dondurulur ve gradyanlar yalnızca $A$ ve $B$ üzerinden yayılır.

Etkili olmakla birlikte, tüm katmanlara tam olarak aynı $r$ rankını vermek, farklı katmanların farklı soyutlama seviyelerini yakaladığı sinir ağlarının heterojen doğasını göz ardı eder. AdaLoRA, artımlı güncellemeyi bir **tekil değer ayrıştırması (SVD)** benzeri parametrelendirme kullanarak yeniden formüle eder:

$$\Delta W = P \Lambda Q$$

burada $P$ ve $Q$ sol ve sağ tekil vektörleri temsil eden ortogonal matrislerdir ve $\Lambda$, **tekil değerleri** içeren köşegen bir matristir. Güncellemeyi bu şekilde parametrelendirerek AdaLoRA, bireysel tekil üçlülerin önemini değerlendirebilir ve ağın amaç fonksiyonuna minimum katkı sağlayanları budayarak dinamik, **tekdüze olmayan bir parametre dağılımı** elde edebilir.

---

### 3. Metodoloji

AdaLoRA'nın temel yeniliği, yinelemeli **önem farkında budama** ve bütçe yeniden dağıtımı mekanizmasında yatar. Algoritma birkaç belirgin aşamadan geçer:

1. **Önem Tahmini:** AdaLoRA, her bir tekil değer ve ilişkili vektörleri için titiz bir önem puanı hesaplar. Bu puan, parametrenin büyüklüğünden ve gradyanından türetilerek hem statik ağırlık katkısını hem de dinamik eğitim geri bildirimini yakalar.
2. **Bütçe Budaması:** Hesaplanan önem puanlarına dayanarak, daha az kritik tekil değerler sistematik olarak budanır. Bu, global parametre kısıtlamasını bozmadan belirli katmanların yerel rankını etkili bir şekilde azaltır.
3. **Parametre Yeniden Dağıtımı:** Budanan bileşenlerden geri kazanılan parametre bütçesi, daha yüksek önem puanları sergileyen katmanlara ve modüllere dinamik olarak yeniden tahsis edilir; böylece model kapasitesinin mimari darboğazlara yönlendirilmesi sağlanır.
4. **Düzenlileştirme:** Sayısal kararsızlığı önlemek ve $P$ ile $Q$ tekil matrislerinde ortogonalliği korumak için AdaLoRA, eğitim yörüngesini istikrarlaştıran özel bir **ortogonallik düzenlileştirme kaybı** içerir.

---

### 4. Kod Örneği

Aşağıda, AdaLoRA'nın temelini oluşturan dinamik rank ayarlama mekanizmasını göstermek için PyTorch tabanlı bir yapı kullanan kavramsal bir Python uygulaması bulunmaktadır.

```python
import torch
import torch.nn as nn

class AdaLoRALinearLayer(nn.Module):
    """
    Dinamik tekil değer parametrelendirmesine sahip AdaLoRA 
    uyarlanmış doğrusal katmanın kavramsal implementasyonu.
    """
    def __init__(self, in_features, out_features, initial_rank):
        super(AdaLoRALinearLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Dondurulmuş önceden eğitilmiş ağırlık matrisi
        self.weight = nn.Parameter(torch.randn(out_features, in_features), requires_grad=False)
        
        # SVD tabanlı parametrelendirme matrisleri
        self.left_matrix = nn.Parameter(torch.randn(out_features, initial_rank))
        self.singular_values = nn.Parameter(torch.ones(initial_rank))
        self.right_matrix = nn.Parameter(torch.randn(initial_rank, in_features))
        
    def forward(self, x):
        # SVD bileşenleri aracılığıyla düşük ranklı adaptasyon güncellemesini hesapla
        delta_w = self.left_matrix @ torch.diag(self.singular_values) @ self.right_matrix
        adapted_weight = self.weight + delta_w
        return nn.functional.linear(x, adapted_weight)

# Katmanı başlangıç rank bütçesi ile başlat
adalora_layer = AdaLoRALinearLayer(in_features=768, out_features=768, initial_rank=16)
dummy_input = torch.randn(2, 64, 768)
output =adalora_layer(dummy_input)
print("İleri geçiş başarıyla tamamlandı, çıktı boyutu:", output.shape)

(Kod örneği bölümünün sonu)
```

---

### 5. Sonuç

**AdaLoRA**, üretken yapay zeka modelleri için **parametre-verimli ince ayar** alanında önemli bir ilerlemeyi temsil eder. Statik, tekdüze rank atamalarından uzaklaşarak ve ilkeli, **SVD tabanlı bir önem tahsisi** çerçevesi sunarak AdaLoRA, kısıtlı parametre bütçelerinin ifade yeteneğini maksimize eder. Bu metodoloji, hesaplama kaynaklarının matematiksel olarak en etkili olduğu kanıtlanmış yerlere yönlendirilmesini sağlar ve aşırı bellek yükleri olmaksızın çeşitli alt görevlerde gelişmiş model performansı elde edilmesine olanak tanır.
