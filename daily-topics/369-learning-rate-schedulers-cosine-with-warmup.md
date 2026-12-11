# Learning Rate Schedulers: Cosine with Warmup

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations of Learning Rate Optimization](#2-theoretical-foundations-of-learning-rate-optimization)
- [3. The Mechanics of Cosine Annealing with Warmup](#3-the-mechanics-of-cosine-annealing-with-warmup)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction
In the domain of deep learning and **Generative Artificial Intelligence**, the optimization landscape of high-dimensional parameter spaces is notoriously non-convex and complex. The choice of optimization algorithm is paramount, but the trajectory dictated by the **learning rate** is frequently the primary determinant of convergence success. Fixed learning rates often fail to balance the competing demands of rapid initial progress and fine-grained late-stage convergence. Consequently, dynamic **learning rate schedulers** have become a cornerstone of modern neural network training. Among these, the **Cosine Annealing with Warmup** schedule has emerged as a gold standard, particularly for training large-scale architectures such as **Transformers** and diffusion models.

### 2. Theoretical Foundations of Learning Rate Optimization
The **learning rate** $\eta$ dictates the step size taken in the direction of the negative gradient during stochastic gradient descent (SGD) or its adaptive variants like **AdamW**. If the learning rate is excessively large, the optimization trajectory may oscillate wildly or diverge entirely. Conversely, if it is too small, the model may become trapped in suboptimal local minima or saddle points, resulting in prohibitively slow training speeds.

Standard schedulers, such as step decay or exponential decay, introduce abrupt changes in the learning rate, which can disrupt the momentum vector and destabilize the optimization process. To mitigate this, advanced schedulers provide a smooth, continuous functional form for learning rate evolution over training epochs or iterations.

### 3. The Mechanics of Cosine Annealing with Warmup
The **Cosine Annealing with Warmup** scheduler combines two distinct phases: a linear **warmup** phase followed by a **cosine decay** phase.

During the **warmup** phase, which spans the initial $T_{\text{warmup}}$ steps, the learning rate increases linearly from a negligible value (often zero or a small fraction of the peak) to a pre-defined peak learning rate $\eta_{\text{max}}$. This phase is crucial for stabilizing the early stages of training, where randomly initialized parameters can produce large, erratic gradients that destabilize adaptive moment estimates.

Following the warmup phase, the **cosine annealing** phase commences. The learning rate is systematically decreased according to a cosine function over a total number of training steps $T_{\max}$:

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{T_{\text{cur}}}{T_{\max}}\pi\right)\right)$$

where $T_{\text{cur}}$ represents the current step, $\eta_{\min}$ is the minimum learning rate, and $\eta_{\max}$ is the peak learning rate. The primary advantage of the cosine curve is its gradual deceleration as it approaches $\eta_{\min}$, allowing the optimizer to settle into flat minima, which heavily correlates with superior generalization performance in deep generative models.

### 4. Code Example
```python
import torch
import math

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_iters, max_iters, min_lr=0.0):
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_iters:
            # Linear warmup phase
            return [base_lr * (step / max(1, self.warmup_iters)) for base_lr in self.base_lrs]
        
        # Cosine annealing phase
        progress = (step - self.warmup_iters) / max(1, self.max_iters - self.warmup_iters)
        return [
            self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            for base_lr in self.base_lrs
        ]

# Example usage with a dummy model and AdamW optimizer
model = torch.nn.Linear(10, 2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = CosineWarmupScheduler(optimizer, warmup_iters=100, max_iters=1000)

(End of code example section)
```

### 5. Conclusion
The **Cosine Annealing with Warmup** learning rate scheduler provides a mathematically rigorous and empirically proven framework for optimizing complex generative architectures. By combining a controlled **linear warmup** to stabilize early gradient dynamics with a smooth **cosine decay** to facilitate convergence into flat minima, this scheduler maximizes both training stability and final generalization capability. As the scale of **Generative AI** models continues to expand, sophisticated optimization schedules of this nature will remain indispensable tools for researchers and practitioners alike.

---
<br>

<a name="türkçe-içerik"></a>
## Öğrenme Oranı Planlayıcıları: Isınma ile Kosinüs (Cosine with Warmup)

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Öğrenme Oranı Optimizasyonunun Teorik Temelleri](#2-öğrenme-oranı-optimizasyonunun-teorik-temelleri)
- [3. Isınma ile Kosinüs Azaltma Mekaniği](#3-isinma-ile-kosinus-azaltma-mekanigi)
- [4. Kod Örneği](#4-kod-ornegi)
- [5. Sonuç](#5-sonuc)

---

### 1. Giriş
Derin öğrenme ve **Üretken Yapay Zeka** alanında, yüksek boyutlu parametre uzaylarının optimizasyon matrisi doğası gereği dışbükey olmayan (non-convex) ve karmaşıktır. Optimizasyon algoritmasının seçimi son derece önemlidir, ancak **öğrenme oranı** (learning rate) tarafından belirlenen yörünge, genellikle yakınsama başarısının birincil belirleyicisidir. Sabit öğrenme oranları, genellikle hızlı başlangıç aşamasındaki ilerleme ile geç aşamadaki ince ayarlı yakınsamanın rekabet eden gereksinimlerini dengelemekte başarısız olur. Sonuç olarak, dinamik **öğrenme oranı planlayıcıları** (learning rate schedulers) modern sinir ağı eğitiminin temel taşı haline gelmiştir. Bunlar arasında, **Isınma ile Kosinüs Azaltma** (Cosine Annealing with Warmup) planlayıcısı, özellikle **Transformer** mimarileri ve difüzyon modelleri gibi büyük ölçekli yapıların eğitilmesi için altın standart olarak ortaya çıkmıştır.

### 2. Öğrenme Oranı Optimizasyonunun Teorik Temelleri
**Öğrenme oranı** $\eta$, stokastik gradyan inişi (SGD) sırasında veya **AdamW** gibi uyarlamalı türevlerinde negatif gradyan yönünde atılan adım boyutunu belirler. Öğrenme oranı aşırı derecede büyükse, optimizasyon yörüngesi vahşi bir şekilde salınabilir veya tamamen sapabilir. Aksine, çok küçükse, model optimal olmayan yerel minimumlarda veya eyer noktalarında (saddle points) sıkışıp kalabilir ve bu da kabul edilemeyecek kadar yavaş eğitim hızlarına yol açabilir.

Adım tabanlı azalma (step decay) veya üstel azalma (exponential decay) gibi standart planlayıcılar, öğrenme oranında ani değişiklikler sunarak momentum vektörünü bozabilir ve optimizasyon sürecini istikrarsızlaştırabilir. Bunu hafifletmek için, gelişmiş planlayıcılar eğitim epoch'ları veya iterasyonları boyunca öğrenme oranının evrimi için pürüzsüz, sürekli bir işlevsel form sağlar.

### 3. Isınma ile Kosinüs Azaltma Mekaniği
**Isınma ile Kosinüs Azaltma** planlayıcı iki farklı aşamayı birleştirir: doğrusal bir **ısınma** (warmup) aşaması ve ardından gelen bir **kosinüs azalma** (cosine decay) aşaması.

İlk $T_{\text{warmup}}$ adımı kapsayan **ısınma** aşamasında, öğrenme oranı ihmal edilebilir bir değerden (genellikle sıfır veya zirvenin küçük bir kesri) önceden tanımlanmış bir zirve öğrenme oranına ($\eta_{\text{max}}$) doğrusal olarak artırılır. Bu aşama, rastgele başlatılmış parametrelerin uyarlamalı moment tahminlerini istikrarsızlaştıran büyük, düzensiz gradyanlar üretebileceği eğitimin erken aşamalarını istikrara kavuşturmak için çok önemlidir.

Isınma aşamasından sonra, **kosinüs azalma** aşaması başlar. Öğrenme oranı, toplam eğitim adımı sayısı $T_{\max}$ üzerinden bir kosinüs fonksiyonuna göre sistematik olarak azaltılır:

$$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{T_{\text{cur}}}{T_{\max}}\pi\right)\right)$$

burada $T_{\text{cur}}$ mevcut adımı, $\eta_{\min}$ minimum öğrenme oranını ve $\eta_{\max}$ zirve öğrenme oranını temsil eder. Kosinüs eğrisinin birincil avantajı, $\eta_{\min}$ değerine yaklaştıkça kademeli olarak yavaşlamasıdır; bu da optimizatörün, derin üretken modellerde üstün genelleştirme performansı ile güçlü bir şekilde ilişkili olan düz minimumlara (flat minima) yerleşmesine olanak tanır.

### 4. Kod Örneği
```python
import torch
import math

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, warmup_iters, max_iters, min_lr=0.0):
        self.warmup_iters = warmup_iters
        self.max_iters = max_iters
        self.min_lr = min_lr
        super().__init__(optimizer)

    def get_lr(self):
        step = self.last_epoch
        if step < self.warmup_iters:
            # Doğrusal ısınma aşaması
            return [base_lr * (step / max(1, self.warmup_iters)) for base_lr in self.base_lrs]
        
        # Kosinüs azaltma aşaması
        progress = (step - self.warmup_iters) / max(1, self.max_iters - self.warmup_iters)
        return [
            self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            for base_lr in self.base_lrs
        ]

# Sahte bir model ve AdamW optimizatörü ile örnek kullanım
model = torch.nn.Linear(10, 2)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
scheduler = CosineWarmupScheduler(optimizer, warmup_iters=100, max_iters=1000)

(Kod örneği bölümünün sonu)
```

### 5. Sonuç
**Isınma ile Kosinüs Azaltma** öğrenme oranı planlayıcısı, karmaşık üretken mimarileri optimize etmek için matematiksel olarak katı ve deneysel olarak kanıtlanmış bir çerçeve sunar. Erken gradyan dinamiklerini istikrara kavuşturmak için kontrollü bir **doğrusal ısınmayı** düz minimumlara yakınsamayı kolaylaştıran pürüzsüz bir **kosinüs azalma** ile birleştirerek, bu planlayıcı hem eğitim kararlılığını hem de nihai genelleştirme yeteneğini maksimize eder. **Üretken Yapay Zeka** modellerinin ölçeği genişlemeye devam ettikçe, bu nitelikteki gelişmiş optimizasyon programları araştırmacılar ve uygulayıcılar için vazgeçilmez araçlar olmaya devam edecektir.






