# The History of the Perceptron

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

---
<a name="english-content"></a>
## English Content
### Table of Contents (EN)
- [1. Introduction](#1-introduction)
- [2. The Origins and the McCulloch-Pitts Neuron](#2-the-origins-and-the-mcculloch-pitts-neuron)
- [3. Rosenblatt and the Birth of the Perceptron](#3-rosenblatt-and-the-birth-of-the-perceptron)
- [4. The Minsky-Papert Critique and the AI Winter](#4-the-minsky-papert-critique-and-the-ai-winter)
- [5. Resurgence and the Modern Era](#5-resurgence-and-the-modern-era)
- [6. Code Example](#6-code-example)
- [7. Conclusion](#7-conclusion)

## 1. Introduction
The **perceptron** stands as a foundational milestone in the history of artificial intelligence, machine learning, and generative AI. Conceptualized in an era when computing was in its infancy, the perceptron introduced the concept of **computational learning** through mathematical abstraction. This comprehensive document examines the historical trajectory of the perceptron, tracing its evolution from early neurological models to its critical role as the precursor of modern **deep learning** architectures.

## 2. The Origins and the McCulloch-Pitts Neuron
Before the advent of the perceptron, the intellectual foundation of neural networks was laid by neurophysiologist **Warren McCulloch** and mathematician **Walter Pitts** in 1943. They proposed a mathematical model of a biological neuron, known as the **McCulloch-Pitts neuron**. This binary threshold unit was capable of performing logical operations such as AND, OR, and NOT. However, the McCulloch-Pitts neuron possessed a critical limitation: its parameters were fixed manually, meaning the system lacked the capacity to **learn** from data autonomously.

## 3. Rosenblatt and the Birth of the Perceptron
In 1957, psychologist **Frank Rosenblatt**, working at the Cornell Aeronautical Laboratory, revolutionized the field by introducing the **perceptron algorithm**. Unlike its predecessor, Rosenblatt's perceptron introduced an automated **learning rule** capable of adjusting numerical **weights** based on training errors. The perceptron was initially implemented in hardware as the **Mark I Perceptron**, housed in a massive cabinet utilizing potentiometers driven by electric motors. Rosenblatt envisioned the perceptron as a self-organizing system capable of pattern recognition, sparking widespread academic enthusiasm and public media attention.

## 4. The Minsky-Papert Critique and the AI Winter
The trajectory of perceptron research experienced a severe disruption in 1969 with the publication of the seminal book *Perceptrons* by **Marvin Minsky** and **Seymour Papert**. The authors rigorously demonstrated that single-layer perceptrons possessed fundamental mathematical limitations. Most notably, they proved that a single-layer perceptron was incapable of computing the simple non-linear **XOR (exclusive OR)** function. This mathematical proof exposed the inability of linear separators to solve non-linearly separable problems. Consequently, funding for artificial intelligence research plummeted, initiating the first **AI Winter** and stalling perceptron research for over a decade.

## 5. Resurgence and the Modern Era
The stagnation of neural network research began to reverse with the popularization of the **backpropagation algorithm** in the mid-1980s, notably championed by David Rumelhart, Geoffrey Hinton, and Ronald Williams. By stacking multiple layers of perceptrons—yielding **multilayer perceptrons (MLPs)**—and employing non-linear activation functions, researchers overcame the historical limitations highlighted by Minsky and Papert. Today, the fundamental mathematics of the perceptron persist at the core of all modern artificial neural networks, serving as the elementary building block for complex architectures powering contemporary **Generative AI** models.

## 6. Code Example
```python
import numpy as np

class SimplePerceptron:
    def __init__(self, input_size, learning_rate=0.01, epochs=100):
        # Initialize weights and bias with zeros
        self.weights = np.zeros(input_size)
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.epochs = epochs

    def activation_function(self, x):
        # Heaviside step function outputting 0 or 1
        return 1 if x >= 0 else 0

    def predict(self, inputs):
        # Compute the weighted sum and apply the activation function
        linear_output = np.dot(inputs, self.weights) + self.bias
        return self.activation_function(linear_output)

    def train(self, training_inputs, labels):
        # Training loop implementing the perceptron learning rule
        for _ in range(self.epochs):
            for inputs, label in zip(training_inputs, labels):
                prediction = self.predict(inputs)
                error = label - prediction
                # Update weights and bias based on the error
                self.weights += self.learning_rate * error * inputs
                self.bias += self.learning_rate * error

# Example usage for logical AND operation
if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])
    
    perceptron = SimplePerceptron(input_size=2)
    perceptron.train(X, y)
    print("Prediction for [1, 1]:", perceptron.predict(np.array([1, 1])))

(End of code example section)
```

## 7. Conclusion
The history of the perceptron reflects the cyclical nature of scientific advancement. From its optimistic inception in the 1950s through the rigorous mathematical critique of the late 1960s, and finally to its modern rebirth within deep learning frameworks, the perceptron remains a testament to the power of computational learning theory. Understanding its historical evolution is essential for comprehending the current landscape of artificial intelligence and generative systems.

---
<br>

<a name="türkçe-içerik"></a>
## Algılayıcının Tarihçesi

[![English](https://img.shields.io/badge/View%20in-English-blue)](#english-content) [![Türkçe](https://img.shields.io/badge/Görüntüle-Türkçe-green)](#türkçe-içerik)

## Türkçe İçerik
### İçindekiler (TR)
- [1. Giriş](#1-giriş)
- [2. Kökenler ve McCulloch-Pitts Nöronu](#2-kökenler-ve-mcculloch-pitts-nöronu)
- [3. Rosenblatt ve Algılayıcının Doğuşu](#3-rosenblatt-ve-algılayıcının-doğuşu)
- [4. Minsky-Papert Eleştirisi ve Yapay Zeka Kışı](#4-minsky-papert-eleştirisi-ve-yapay-zeka-kışı)
- [5. Yeniden Canlanma ve Modern Dönem](#5-yeniden-canlanma-ve-modern-dönem)
- [6. Kod Örneği](#6-kod-örneği)
- [7. Sonuç](#7-sonuç)

## 1. Giriş
**Algılayıcı (perceptron)**, yapay zeka, makine öğrenimi ve üretken yapay zeka tarih tarihi gelişiminde temel bir dönüm noktası olarak durmaktadır. Bilgisayar bilimlerinin ilk yıllarında kavramsallaştırılan algılayıcı, matematiksel soyutlama yoluyla **hesaplamalı öğrenme** kavramını tanıttı. Bu kapsamlı belge, algılayıcının erken dönem nörolojik modellerden modern **derin öğrenme** mimarilerinin öncüsü olma rolüne kadar uzanan evrimini inceleyerek tarihsel yörüngesini ele almaktadır.

## 2. Kökenler ve McCulloch-Pitts Nöronu
Algılayıcının ortaya çıkışından önce, sinir ağlarının entelektüel temeli 1943 yılında nörofizyolog **Warren McCulloch** ve matematikçi **Walter Pitts** tarafından atılmıştır. Bu araştırmacılar, biyolojik bir nörona ait matematiksel bir model olan **McCulloch-Pitts nöronu**nu öne sürmüşlerdir. Bu ikili eşik birimi; VE, VEYA ve DEĞİL gibi mantıksal işlemleri gerçekleştirebilme yeteneğine sahipti. Bununla birlikte, McCulloch-Pitts nöronu kritik bir sınırlılığa sahipti: parametreleri manuel olarak belirleniyordu, yani sistem verilerden otonom bir şekilde **öğrenme** kapasitesinden yoksundu.

## 3. Rosenblatt ve Algılayıcının Doğuşu
1957 yılında, Cornell Havacılık Laboratuvarı'nda çalışan psikolog **Frank Rosenblatt**, **algılayıcı algoritmasını** tanıtarak alanda devrim yaratmıştır. Selefinden farklı olarak Rosenblatt'ın algılayıcısı, eğitim hatalarına dayanarak sayısal **ağırlıkları** ayarlama kapasitesine sahip otomatize edilmiş bir **öğrenme kuralı** sunmuştur. Algılayıcı başlangıçta, elektrik motorlarıyla çalışan potansiyometreler kullanan devasa bir kabin içindeki **Mark I Algılayıcı** şeklinde donanımsal olarak uygulanmıştır. Rosenblatt algılayıcıyı, örüntü tanıma yeteneğine sahip, kendi kendine organize olan bir sistem olarak tasavvur etmiş; bu durum akademik çevrelerde büyük bir coşku ve medya ilgisi uyandırmıştır.

## 4. Minsky-Papert Eleştirisi ve Yapay Zeka Kışı
Algılayıcı araştırmalarının yörüngesi, 1969 yılında **Marvin Minsky** ve **Seymour Papert** tarafından yazılan çığır açıcı *Perceptrons* kitabının yayınlanmasıyla ciddi bir kesintiye uğramıştır. Yazarlar, tek katmanlı algılayıcıların temel matematiksel sınırlamalara sahip olduğunu titizlikle kanıtlamışlardır. Özellikle, tek katmanlı bir algılayıcının basit ve doğrusal olmayan **XOR (özel veya)** mantıksal fonksiyonunu hesaplayamayacağını kanıtlamışlardır. Bu matematiksel ispat, doğrusal ayıraçların doğrusal olarak ayrılamayan problemleri çözme konusundaki yetersizliğini gözler önüne sermiştir. Sonuç olarak, yapay zeka araştırmalarına sağlanan finansman düşmüş, ilk **Yapay Zeka Kışı** başlamış ve algılayıcı araştırmaları on yıldan uzun süre durmuştur.

## 5. Yeniden Canlanma ve Modern Dönem
Sinir ağı araştırmalarındaki duraklama, 1980'lerin ortalarında David Rumelhart, Geoffrey Hinton ve Ronald Williams tarafından savunulan **geri yayılım (backpropagation)** algoritmasının popülerleşmesiyle tersine dönmeye başlamıştır. Birden fazla algılayıcı katmanının üst üste bindirilmesiyle **çok katmanlı algılayıcılar (MLP)** elde edilmiş ve doğrusal olmayan aktivasyon fonksiyonları kullanılarak Minsky ile Papert'in vurguladığı tarihi sınırlamalar aşılmıştır. Günümüzde algılayıcının temel matematiği, tüm modern yapay sinir ağlarının merkezinde yer almaya devam etmekte ve çağdaş **Üretken Yapay Zeka** modellerine güç veren karmaşık mimariler için temel yapı taşı olarak hizmet vermektedir.

## 6. Kod Örneği
```python
import numpy as np

class SimplePerceptron:
    def __init__(self, input_size, learning_rate=0.01, epochs=100):
        # Agirliklari ve bias degerini sifirlarla baslat
        self.weights = np.zeros(input_size)
        self.bias = 0.0
        self.learning_rate = learning_rate
        self.epochs = epochs

    def activation_function(self, x):
        # 0 veya 1 üreten Heaviside basamak fonksiyonu
        return 1 if x >= 0 else 0

    def predict(self, inputs):
        # Agirlikli toplami hesapla ve aktivasyon fonksiyonunu uygula
        linear_output = np.dot(inputs, self.weights) + self.bias
        return self.activation_function(linear_output)

    def train(self, training_inputs, labels):
        # Algilayici ogrenme kuralini uygulayan egitim dongusu
        for _ in range(self.epochs):
            for inputs, label in zip(training_inputs, labels):
                prediction = self.predict(inputs)
                error = label - prediction
                # Hataya gore agirliklari ve biasi guncelle
                self.weights += self.learning_rate * error * inputs
                self.bias += self.learning_rate * error

# VE mantiksal islemi icin ornek kullanim
if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])
    
    perceptron = SimplePerceptron(input_size=2)
    perceptron.train(X, y)
    print("[1, 1] icin tahmin:", perceptron.predict(np.array([1, 1])))

(Kod örneği bölümünün sonu)
```

## 7. Sonuç
Algılayıcının tarihi, bilimsel ilerlemenin döngüsel doğasını yansıtmaktadır. 1950'lerdeki iyimser başlangıcından 1960'ların sonundaki titiz matematiksel eleştirisine ve nihayetinde derin öğrenme çerçeveleri içindeki modern yeniden doğuşuna kadar algılayıcı, hesaplamalı öğrenme teorisinin gücünün bir kanıtı olmaya devam etmektedir. Tarihsel evrimini anlamak, yapay zekanın ve üretken sistemlerin mevcut manzarasını kavramak için esastır.

