import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def gerar_dataset_formas(num_amostras=400, tamanho=15):
    X_imagens = []
    X_vetores = []
    y_labels = []
    
    for _ in range(num_amostras):
        img = np.zeros((tamanho, tamanho))
        forma = np.random.choice(['quadrado', 'circulo'])
        
        if forma == 'quadrado':
            img[4:11, 4:11] = 1.0
            label = 0
        else:
            centro = 7
            for i in range(tamanho):
                for j in range(tamanho):
                    if (i - centro)**2 + (j - centro)**2 <= 16:
                        img[i, j] = 1.0
            label = 1
            
        ruido = np.random.normal(0, 0.2, (tamanho, tamanho))
        img = np.clip(img + ruido, 0, 1)
        
        vetor_numerico = img.flatten()
        
        X_imagens.append(img)
        X_vetores.append(vetor_numerico)
        y_labels.append(label)
        
    return np.array(X_imagens), np.array(X_vetores), np.array(y_labels)

X_img, X_num, y = gerar_dataset_formas(num_amostras=500)

X_treino, X_teste, y_treino, y_teste, img_treino, img_teste = train_test_split(
    X_num, y, X_img, test_size=0.2, random_state=42
)

modelo_svm = svm.SVC(kernel='linear')
modelo_svm.fit(X_treino, y_treino)

previsoes = modelo_svm.predict(X_teste)

acuracia = accuracy_score(y_teste, previsoes)
print(f"\nAcurácia do modelo: {acuracia * 100:.2f}%")
print(classification_report(y_teste, previsoes))

fig, axes = plt.subplots(1, 5, figsize=(12, 3))
nomes_classes = {0: 'Quadrado', 1: 'Círculo'}

for i, ax in enumerate(axes):
    ax.imshow(img_teste[i], cmap='gray')
    titulo = f"Real: {nomes_classes[y_teste[i]]}\nPrev: {nomes_classes[previsoes[i]]}"
    ax.set_title(titulo)
    ax.axis('off')

plt.tight_layout()
plt.show()