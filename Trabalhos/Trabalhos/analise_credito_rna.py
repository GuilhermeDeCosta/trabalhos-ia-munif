import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# =====================================================================
# DADOS DO PROBLEMA: RECUPERAÇÃO DE CRÉDITO (SERASA LNO)
# x1: Cliente atendeu a ligação? (0 = Não, 1 = Sim)
# x2: Cliente respondeu no WhatsApp? (0 = Não, 1 = Sim)
# =====================================================================
X_contatos = np.array([
    [0, 0], # Não atendeu, não respondeu
    [0, 1], # Não atendeu, mas respondeu Whats
    [1, 0], # Atendeu, mas ignorou Whats
    [1, 1]  # Atendeu e respondeu Whats
])

# Regras de Negócio (Mesma lógica das portas lógicas, mas com cara de projeto)
y_acordo_alto = np.array([0, 0, 0, 1])   # (AND) Só fecha acordo alto se engajar nos dois canais
y_acordo_minimo = np.array([0, 1, 1, 1]) # (OR) Fecha acordo mínimo se responder em pelo menos um canal
y_comportamento_suspeito = np.array([0, 1, 1, 0]) # (XOR) Anomalia: Responde um e bloqueia o outro. Se ignora tudo ou aceita tudo, é normal.

def testar_modelo_credito(nome, modelo, X, y):
    """Função base do professor, adaptada pros nossos prints"""
    modelo.fit(X, y)
    pred = modelo.predict(X)

    tabela = pd.DataFrame({
        "Ligacao (x1)": X[:, 0],
        "Whats (x2)": X[:, 1],
        "Real": y,
        "Previsao do Modelo": pred
    })

    print(f"\n=== {nome} ===")
    print(tabela)
    print(f"Acurácia: {accuracy_score(y, pred):.2f}")

    return modelo

# 1. Testando modelo simples para Acordo Alto (Lógica AND)
perceptron_alto = Perceptron(max_iter=20, eta0=0.1, shuffle=False, random_state=42)
testar_modelo_credito("Perceptron - Regra: Acordo Alto", perceptron_alto, X_contatos, y_acordo_alto)

# 2. Testando modelo simples para Acordo Mínimo (Lógica OR)
perceptron_minimo = Perceptron(max_iter=20, eta0=0.1, shuffle=False, random_state=42)
testar_modelo_credito("Perceptron - Regra: Acordo Mínimo", perceptron_minimo, X_contatos, y_acordo_minimo)

# 3. Tentando achar Comportamento Suspeito com modelo simples (Lógica XOR - O Perceptron vai falhar aqui)
perceptron_suspeito = Perceptron(max_iter=20, eta0=0.1, shuffle=False, random_state=42)
testar_modelo_credito("Perceptron - Regra: Comportamento Suspeito", perceptron_suspeito, X_contatos, y_comportamento_suspeito)

# 4. Usando Rede Neural (MLP) para resolver o Comportamento Suspeito
mlp_suspeito = MLPClassifier(
    hidden_layer_sizes=(4,),
    activation="logistic",
    solver="lbfgs",
    max_iter=10000,
    random_state=42
)
testar_modelo_credito("Rede Neural (MLP) - Regra: Comportamento Suspeito", mlp_suspeito, X_contatos, y_comportamento_suspeito)

# =====================================================================
# EXTRAINDO OS PESOS DA REDE NEURAL PARA O RELATÓRIO
# =====================================================================
print("\n=== Estrutura da Rede Neural Treinada ===")
print("Camadas ocultas:", mlp_suspeito.hidden_layer_sizes)
print("Número de saídas:", mlp_suspeito.n_outputs_)

print("\n=== Analisando os Pesos Gerados ===")
W1 = mlp_suspeito.coefs_[0]       
b1 = mlp_suspeito.intercepts_[0]  

df_W1 = pd.DataFrame(
    W1,
    index=["Ligação", "WhatsApp"],
    columns=[f"Neurônio Oculto {i+1}" for i in range(W1.shape[1])]
)
print("\nPesos da entrada para a camada oculta:")
display(df_W1) if 'display' in globals() else print(df_W1)

# =====================================================================
# PLOTANDO A ARQUITETURA DA REDE (Código de visualização do Professor)
# =====================================================================
def desenhar_rede_mlp(modelo):
    camadas = [modelo.n_features_in_]
    if isinstance(modelo.hidden_layer_sizes, int):
        camadas.append(modelo.hidden_layer_sizes)
    else:
        camadas.extend(modelo.hidden_layer_sizes)
    camadas.append(modelo.n_outputs_)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")

    neuron_positions = []
    for camada_idx, n_neuronios in enumerate(camadas):
        y_positions = []
        for i in range(n_neuronios):
            y = (n_neuronios - 1) / 2 - i
            y_positions.append(y)

            if camada_idx == 0:
                label = f"x{i+1}\nContato"
            elif camada_idx == len(camadas) - 1:
                label = "y\nAlerta"
            else:
                label = f"h{i+1}"

            circle = plt.Circle((camada_idx, y), 0.15, fill=False, linewidth=2, color='#2c3e50')
            ax.add_patch(circle)
            ax.text(camada_idx, y, label, ha="center", va="center", fontsize=9)
        neuron_positions.append(y_positions)

    for camada_idx, W in enumerate(modelo.coefs_):
        for i in range(W.shape[0]):      
            for j in range(W.shape[1]):  
                x1, y1 = camada_idx, neuron_positions[camada_idx][i]
                x2, y2 = camada_idx + 1, neuron_positions[camada_idx + 1][j]
                peso = W[i, j]
                
                ax.plot([x1, x2], [y1, y2], linewidth=1, color='#bdc3c7', zorder=1)
                
                xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
                ax.text(xm, ym, f"{peso:.1f}", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.8))

    ax.set_title("Rede MLP: Detecção de Anomalias em Contatos", fontsize=14, pad=20)
    plt.show()

print("\n=> Gerando gráfico da rede neural...")
desenhar_rede_mlp(mlp_suspeito)

# Mostrando as probabilidades finais
probs = mlp_suspeito.predict_proba(X_contatos)
print("\nLigação | Whats | Fraude Real | Previsto | Probabilidade do Modelo")
print("-" * 65)
for entrada, esperado, previsto, prob in zip(X_contatos, y_comportamento_suspeito, mlp_suspeito.predict(X_contatos), probs):
    print(f"   {entrada[0]}    |   {entrada[1]}   |      {esperado}      |     {previsto}    | {prob}")