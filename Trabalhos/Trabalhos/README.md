# Classificação de Imagens com SVM (Trabalho AULA007)

Este projeto demonstra a aplicação do algoritmo Support Vector Machine (SVM) para classificação de dados não textuais (imagens).

**O grande objetivo aqui é provar um conceito:** O SVM não trabalha com "imagens" diretamente. Ele trabalha com vetores numéricos. 

Para isso, o script faz o seguinte:
1. Gera um dataset sintético de imagens 15x15 pixels (círculos e quadrados).
2. Aplica a função de extração de características (transformando a matriz 2D de pixels em um vetor 1D com 225 atributos numéricos).
3. Treina o SVM com esses vetores numéricos para encontrar o hiperplano de separação.
4. Testa a precisão do modelo.

## Como rodar
Instale as dependências caso não tenha:
```bash
pip install numpy matplotlib scikit-learn