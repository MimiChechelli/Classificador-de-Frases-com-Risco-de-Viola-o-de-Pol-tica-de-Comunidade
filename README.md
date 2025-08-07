# Classificador de Frases com Risco de Violação de Política de Comunidade

Este projeto apresenta um modelo de **classificação de texto**, capaz de identificar frases que possam violar políticas de comunidade (como violação de normas de conduta, linguagem imprópria ou discurso agressivo). É uma iniciativa puramente educacional e técnica, com foco em boas práticas de detecção de conteúdo sensível.

---

## Contexto e Inspiração

O projeto foi inspirado por um vídeo que aborda o tema do **abuso infantil** como problema social e alerta à necessidade de tecnologias responsáveis. A ideia foi ampliar essa motivação para a criação de um modelo com aplicação mais generalista — sem tratar especificamente de cenários sensíveis — e focar em violação de políticas de moderação geral. Ou seja, é uma adaptação segura a partir de um tema delicado para fins de demonstração técnica.

Vídeo inspirador:

[adultização (vídeo sobre abuso infantil)](https://www.youtube.com/watch?v=FpsCzFGL1LE&utm_source=chatgpt.com)

---

## Objetivos

* Criar um classificador capaz de distinguir frases **adequadas** de **potencialmente violadoras** de políticas de comunidade.
* Demonstrar pipeline típico em projetos de NLP: **coleta**, **pré-processamento**, **treino de modelo**, **avaliação**, **documentação ética**.
* Publicar um projeto seguro para portfólio, com foco técnico e boas práticas, minimizando usos indevidos.

---

## Funcionalidades

* Pré-processamento de texto (remoção de URLs, menções, hashtags e limpeza básica).
* Vetorização com **TF‑IDF** e/ou embeddings (opcionalmente com **BERT pre‑treinado**).
* Modelos comparativos:

  * Regressão logística ou SVM para baseline leve.
  * BERT fine-tuned para demonstração de técnica moderna.
* Avaliação com métricas como **accuracy**, **precision**, **recall** e **F1‑score**.
* Documentação clara sobre usos permitidos e situações que requerem cuidado adicional.

---

## Estrutura do Repositório

```
.
├── data/
│   ├── synthetic_samples.csv        # Exemplo de frases geradas para treino
│   └── README.md                    # Descrição da origem dos dados (sintéticos)
├── notebooks/
│   └── training_experiment.ipynb    # Experimentos de treino e análise visual
├── src/
│   ├── preprocess.py                # Funções de limpeza e vetorização
│   ├── train_model.py               # Script de treinamento e avaliação
│   └── predict.py                   # Função de inferência em novas frases
├── requirements.txt                 # Dependências (p.ex.: scikit-learn, transformers)
├── README.md                        # Documentação principal (this file)
└── LICENSE                          # Licença aberta (ex: MIT License)
```

---

## Como usar

1. Clone o repositório.
2. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```
3. Execute o notebook `training_experiment.ipynb` para explorar os dados, treinar modelos e testar predições.
4. Utilize `src/predict.py` para fazer classificações em novas frases.

---

## Notas Éticas Importantes

* **Este projeto é apenas para fins educacionais.**
* O modelo não deve ser usado para analisar textos reais sensíveis, especialmente envolvendo crianças, sem supervisão ética e autorização legal.
* Os dados são **totalmente sintéticos** e não refletem exemplos reais de violação de política.
* Quaisquer usos comerciais ou aplicações no mundo real devem seguir diretrizes de proteção de dados, privacidade e ética.
* Se você encontrar conteúdo ilegal ou abusivo em contexto real, denuncie aos órgãos competentes.

---

## Possíveis Extensões Futuras

* Atingir moderação multilíngue (outros idiomas além do português).
* Incluir explicabilidade no modelo (SHAP, LIME) para demonstrar os fatores que levaram à classificação.
* Simular cenários de moderação automatizada — mantendo sempre foco técnico e ético.

⚙️ Expansões futuras — por que valem a pena:
✅ BERT (ou outro transformer)
Vantagem: Muito mais eficaz que TF-IDF em entender o significado semântico de frases (ex: ironia, contexto).

Ideal para: Detecção de conteúdo ambíguo ou linguagem disfarçada.

Custo: Mais pesado (requer mais memória e tempo de treino).

📊 Visualizações com matplotlib
Vantagem: Ajuda a entender distribuição dos dados, desempenho por categoria, matriz de confusão, etc.

Ideal para: Apresentações, relatórios, análises qualitativas.

Custo: Leve. Fácil de implementar.

🧠 SHAP (ou LIME) — interpretabilidade
Vantagem: Explica o “porquê” da decisão do modelo (ex: "essa frase foi classificada como suspeita por causa da palavra zap").

Ideal para: Transparência, confiança, avaliação ética do modelo.

Custo: Pode ser mais lento em modelos complexos, mas muito útil para validação.