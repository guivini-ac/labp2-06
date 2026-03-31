> **Disciplina:** Tópicos em Inteligência Artificial — 2026.1  
> **Professor:** Prof. Dimmy Magalhães  
> **Instituição:** iCEV - Instituto de Ensino Superior  
> **Laboratório:** P2-06

# Laboratório 6 - P2: Construindo um Tokenizador BPE e Explorando o WordPiece

## Descrição

Este laboratório implementa o algoritmo **Byte Pair Encoding (BPE)** do zero e explora o funcionamento do **WordPiece** por meio da biblioteca Hugging Face Transformers, demonstrando como modelos de linguagem modernos lidam com tokenização de sub-palavras.

## Estrutura do Repositório

```
├── bpe_tokenizer.py   # Script principal com as 3 tarefas
└── README.md          # Este arquivo
```

## Requisitos

```bash
pip install transformers torch
```

## Como Executar

```bash
python bpe_tokenizer.py
```

---

## Tarefas Implementadas

### Tarefa 1 – Motor de Frequências

A função `get_stats(vocab)` varre o corpus de treinamento (representado como dicionário de palavras segmentadas em caracteres com símbolo especial `</w>`) e conta a frequência de todos os pares adjacentes de símbolos. A validação confirma que o par `('e', 's')` retorna contagem máxima de **9** (6 ocorrências em *newest* + 3 em *widest*).

### Tarefa 2 – Loop de Fusão

A função `merge_vocab(pair, v_in)` substitui todas as ocorrências isoladas do par mais frequente pela versão unificada (ex: `'e s'` → `'es'`), evoluindo o vocabulário a cada iteração. O loop principal executa **5 iterações (K=5)**, imprimindo o par fundido e o estado do vocabulário a cada rodada. Após as 5 iterações é possível observar a formação de tokens morfológicos lógicos como o sufixo **`est`** e **`est</w>`**.

### Tarefa 3 – WordPiece com BERT Multilíngue

Utiliza o `bert-base-multilingual-cased` da Hugging Face para tokenizar a frase de teste com vocabulário morfologicamente complexo.

---

## O que significam os sinais `##` nos tokens WordPiece?

Ao tokenizar com o modelo BERT, tokens como `##mente`, `##ais` ou `##âmetros` são produzidos. O prefixo `##` é a notação do algoritmo **WordPiece** para indicar que aquele fragmento **não é o início de uma palavra** — ele é uma continuação (sufixo) de uma palavra que foi particionada.

Por exemplo, a palavra *"inconstitucionalmente"* pode ser segmentada em:
```
['in', '##con', '##sti', '##tu', '##cion', '##al', '##mente']
```
O primeiro token `'in'` não carrega `##` porque inicia a palavra. Todos os fragmentos seguintes recebem `##` para sinalizar que devem ser "colados" ao token anterior ao reconstruir a palavra original.

### Por que sub-palavras evitam o travamento por vocabulário desconhecido?

Modelos com tokenização por **palavras inteiras** possuem um problema fundamental: qualquer palavra fora do vocabulário treinado (neologismos, nomes próprios, erros de digitação, termos técnicos) é substituída por um token especial `[UNK]` (*unknown*), fazendo o modelo perder completamente a informação semântica daquela palavra.

O WordPiece resolve isso decompondo qualquer palavra, por mais rara que seja, em fragmentos menores que **já existem no vocabulário**. Uma palavra como *"transformer"* pode não estar no vocabulário como unidade completa, mas seus fragmentos (`'trans'`, `'##form'`, `'##er'`) certamente estão. Isso garante que:

1. **Nenhuma palavra gera `[UNK]`** — sempre há uma decomposição possível até o nível de caracteres individuais.
2. **O vocabulário permanece compacto** (tipicamente 30.000–50.000 tokens) ao invés de crescer indefinidamente com cada nova palavra do idioma.
3. **Morfologia é preservada** — sufixos como `##mente`, `##ção`, `##ista` carregam significado gramatical reutilizável em diferentes palavras.

Essa estratégia foi fundamental para o sucesso de modelos como o BERT e o Transformer original (*Attention Is All You Need*), que utilizaram vocabulários de 32.000 a 37.000 tokens para cobrir múltiplos idiomas de forma eficiente.
