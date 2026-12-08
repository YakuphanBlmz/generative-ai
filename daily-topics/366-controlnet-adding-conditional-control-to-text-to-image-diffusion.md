# ControlNet: Adding Conditional Control to Text-to-Image Diffusion

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content

### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. Theoretical Foundations](#2-theoretical-foundations)
- [3. Architecture and Methodology](#3-architecture-and-methodology)
- [4. Code Example](#4-code-example)
- [5. Conclusion](#5-conclusion)

---

### 1. Introduction

In the domain of **Generative Artificial Intelligence**, text-to-image **diffusion models** have revolutionized the synthesis of high-resolution visual media from textual descriptions. Architectures such as Stable Diffusion have demonstrated remarkable capabilities in generating diverse and aesthetically pleasing images. However, a persistent challenge in these systems is the precise control over spatial composition, pose, depth, and structural integrity using textual prompts alone. Natural language is inherently ambiguous for conveying precise spatial coordinates and geometric layouts. To bridge this gap, Lvmin Zhang and Maneesh Agrawala introduced **ControlNet**, a neural network architecture designed to add spatial conditioning controls to large-scale text-to-image diffusion models without compromising their pre-trained weights.

### 2. Theoretical Foundations

Standard text-to-image diffusion models operate by iteratively denoising a latent representation conditioned on text embeddings derived from models like CLIP. Mathematically, the forward process adds Gaussian noise to an image, while the reverse process learns to predict and remove this noise. Let $\epsilon_\theta(x_t, t, c)$ represent the original noise prediction network, where $x_t$ is the noisy latent at time step $t$, and $c$ is the text context. 

ControlNet expands this paradigm by introducing task-specific conditioning vectors, such as Canny edges, Hough lines, user scribbles, human poses, or depth maps. Instead of fine-tuning the entire massive network—which risks catastrophic forgetting and requires immense computational overhead—ControlNet freezes the original network blocks and creates a trainable copy of the encoding layers.

### 3. Architecture and Methodology

The core innovation of ControlNet lies in its structural design:

1. **Locked Weights and Trainable Copies**: The original neural network blocks are marked as "locked," preserving the vast semantic knowledge acquired during massive pre-training. Concurrently, a "trainable copy" of these blocks is created.
2. **Zero Convolutional Layers**: To connect the locked model and the trainable copy, ControlNet introduces **zero convolutions** ($1 \times 1$ convolutions where both weight and bias are initialized to zero). At the start of training, these layers output zeros, ensuring that no sudden, harmful gradient shocks destabilize the pre
-trained model. As training progresses, the zero convolutions gradually learn to scale and integrate the conditional controls.
3. **Full-Stack Integration**: The trainable blocks receive task-specific conditioning images and inject the processed features directly into the decoding layers of the original diffusion model via shortcut connections. This maintains spatial fidelity throughout the generation process.

### 4. Code Example

```python
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

# Initialize the ControlNet model with a pre-trained Canny edge detector checkpoint
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16
)

# Load the primary stable diffusion pipeline with the integrated ControlNet
pipeline = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", 
    controlnet=controlnet, 
    torch_dtype=torch.float16
).to("device")

# Define the text prompt and conditioning image
prompt = "A high-quality architectural photo of a modern futuristic house"
image = load_image("canny_edge_input.png")

# Generate the conditionally controlled image
output_image = pipeline(prompt, image=image, num_inference_steps=30).images[0]
output_image.save("generated_result.png")

(End of code example section)
```

### 5. Conclusion

**ControlNet** represents a significant milestone in controllable generative modeling. By decoupling the spatial conditioning mechanism from the foundational text-to-image weights and utilizing zero convolutions for stable optimization, it enables practitioners to guide diffusion models with unprecedented precision. Its modular nature allows the seamless integration of diverse conditioning inputs, cementing its status as an indispensable tool in modern computer vision and generative AI pipelines.

---
<br>

<a name="türkçe-içerik"></a>
## Kontrol Noktası: Metinden Görsele Yayılma Modellerine Koşullu Kontrol Ekleme

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik

### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Teorik Temeller](#2-teorik-temeller)
- [3. Mimari ve Metodoloji](#3-mimari-ve-metodoloji)
- [4. Kod Örneği](#4-kod-örneği)
- [5. Sonuç](#5-sonuç)

---

### 1. Giriş

**Üretken Yapay Zeka** alanında, metinden görsele **yayılma modelleri (diffusion models)**, metinsel açıklamalardan yüksek çözünürlüklü görsel medya sentezinde devrim yaratmıştır. Stable Diffusion gibi mimariler, çeşitli ve estetik açıdan hoş görseller üretme konusunda dikkate değer yetenekler sergilemiştir. Bununla birlikte, bu sistemlerdeki kalıcı bir zorluk, yalnızca metin komutları (prompt) kullanılarak uzamsal kompozisyon, poz, derinlik ve yapısal bütünlük üzerinde hassas kontrol sağlamaktır. Doğal dil, kesin uzamsal koordinatları ve geometrik düzenleri aktarmak için doğası gereği belirsizdir. Bu boşluğu doldurmak için Lvmin Zhang ve Maneesh Agrawala, önceden eğitilmiş ağırlıklarını tehlikeye atmadan büyük ölçekli metinden görsele yayılma modellerine uzamsal koşullandırma kontrolleri eklemek için tasarlanmış bir sinir ağı mimarisi olan **ControlNet**'i tanıttı.

### 2. Teorik Temeller

Standart metinden görsele yayılma modelleri, CLIP gibi modellerden türetilen metin gömmelerine (embeddings) koşullandırılmış gizli bir temsili yinelemeli olarak gürültüden arındırarak çalışır. Matematiksel olarak, ileri süreç bir görüntüye Gauss gürültüsü eklerken, ters süreç bu gürültüyü tahmin etmeyi ve kaldırmayı öğrenir. Orijinal gürültü tahmin ağını $\epsilon_\theta(x_t, t, c)$ olarak temsil edelim; burada $x_t$ $t$ zaman adımındaki gürültülü gizli değişkeni ve $c$ metin bağlamını ifade eder.

ControlNet; Canny kenarları, Hough çizgileri, kullanıcı karalamaları, insan pozları veya derinlik haritaları gibi görev odaklı koşullandırma vektörleri ekleyerek bu paradigmayı genişletir. Bütün devasa ağı yeniden eğitmek (ki bu felaket düzeyinde unutma riski taşır ve büyük hesaplama yükü gerektirir) yerine, ControlNet orijinal ağ bloklarını dondurur ve kodlama katmanlarının eğitilebilir bir kopyasını oluşturur.

### 3. Mimari ve Metodoloji

ControlNet'in temel inovasyonu yapısal tasarımında yatar:

1. **Kilitli Ağırlıklar ve Eğitilebilir Kopyalar**: Orijinal sinir ağı blokları "kilitli" olarak işaretlenir ve devasa ön eğitim sırasında kazanılan geniş semantik bilgi korunur. Eş zamanlı olarak, bu blokların "eğitilebilir bir kopyası" oluşturulur.
2. **Sıfır Evrişim Katmanları (Zero Convolutions)**: Kilitli model ile eğitilebilir kopya arasında bağlantı kurmak için ControlNet, hem ağırlığı hem de yanlılığı (bias) sıfıra başlıklandırılmış $1 \times 1$ evrişimler olan **sıfır evrişimleri** sunar. Eğitimin başlangıcında, bu katmanlar sıfır çıktı verir ve bu da ani, zararlı gradyan şoklarının önceden eğitilmiş modeli istikrarsızlaştırmamasını sağlar. Eğitim ilerledikçe, sıfır evrişimler koşullu kontrolleri kademeli olarak ölçeklendirmeyi ve entegre etmeyi öğrenir.
3. **Tam Yığın Entegrasyonu**: Eğitilebilir bloklar, göreve özel koşullandırma görüntülerini alır ve işlenen özellikleri kısayol bağlantıları aracılığıyla doğrudan orijinal yayılma modelinin kod çözme (decoding) katmanlarına enjekte eder. Bu, üretim süreci boyunca uzamsal sadakati korur.

### 4. Kod Örneği

```python
import torch
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

# Önceden eğitilmiş bir Canny kenar dedektörü kontrol noktası ile ControlNet modelini başlatma
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-canny", torch_dtype=torch.float16
)

# Entegre ControlNet ile birincil stable diffusion boru hattını (pipeline) yükleme
pipeline = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", 
    controlnet=controlnet, 
    torch_dtype=torch.float16
).to("device")

# Metin komutunu ve koşullandırma görüntüsünü tanımlama
prompt = "Modern futuristik bir evin yüksek kaliteli mimari fotoğrafı"
image = load_image("canny_edge_input.png")

# Koşullu olarak kontrol edilen görüntüyü oluşturma
output_image = pipeline(prompt, image=image, num_inference_steps=30).images[0]
output_image.save("generated_result.png")

(Kod örneği bölümünün sonu)
```

### 5. Sonuç

**ControlNet**, kontrol edilebilir üretken modelleme alanında önemli bir kilometre taşını temsil eder. Uzamsal koşullandırma mekanizmasını temel metinden görsele ağırlıklarından ayırarak ve kararlı optimizasyon için sıfır evrişimleri kullanarak, uygulayıcıların yayılma modellerini benzeri görülmemiş bir hassasiyetle yönlendirmesini sağlar. Modüler doğası, farklı koşullandırma girdilerinin sorunsuz bir şekilde entegre edilmesine olanak tanır ve modern bilgisayarlı görü ile üretken yapay zeka boru hatlarında vazgeçilmez bir araç olarak yerini sağlamlaştırır.










