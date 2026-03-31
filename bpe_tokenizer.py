# Laboratório 6 - P2: Construindo um Tokenizador BPE e Explorando o WordPiece

# ===========================================================================
# TAREFA 1: O Motor de Frequências
# ===========================================================================

vocab = {
    'l o w </w>': 5,
    'l o w e r </w>': 2,
    'n e w e s t </w>': 6,
    'w i d e s t </w>': 3
}


def get_stats(vocab):
    """
    Recebe o dicionário de vocabulário e retorna as frequências
    de todos os pares adjacentes de símbolos.
    """
    pairs = {}
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i + 1])
            pairs[pair] = pairs.get(pair, 0) + freq
    return pairs


# Validação da Tarefa 1
stats = get_stats(vocab)
print("=" * 60)
print("TAREFA 1 - Validação do par mais frequente")
print("=" * 60)
best_pair = max(stats, key=lambda x: stats[x])
print(f"Par mais frequente: {best_pair} → contagem: {stats[best_pair]}")
print(f"Contagem do par ('e', 's'): {stats.get(('e', 's'), 0)}")
print()


# ===========================================================================
# TAREFA 2: O Loop de Fusão
# ===========================================================================

import re


def merge_vocab(pair, v_in):
    """
    Recebe o par mais frequente e o dicionário atual.
    Substitui todas as ocorrências do par isolado pela versão unificada
    e retorna o dicionário atualizado.
    """
    v_out = {}
    # Cria um padrão que identifica o par como símbolos isolados (separados por espaço)
    bigram = re.escape(' '.join(pair))
    pattern = re.compile(r'(?<!\S)' + bigram + r'(?!\S)')
    replacement = ''.join(pair)
    for word in v_in:
        new_word = pattern.sub(replacement, word)
        v_out[new_word] = v_in[word]
    return v_out


print("=" * 60)
print("TAREFA 2 - Loop Principal de Treinamento (K=5 iterações)")
print("=" * 60)

for i in range(5):
    stats = get_stats(vocab)
    best_pair = max(stats, key=lambda x: stats[x])
    vocab = merge_vocab(best_pair, vocab)
    print(f"\nIteração {i + 1}:")
    print(f"  Par fundido: {best_pair}")
    print(f"  Vocabulário atual: {vocab}")

print()


# ===========================================================================
# TAREFA 3: Integração Industrial e WordPiece
# ===========================================================================

print("=" * 60)
print("TAREFA 3 - WordPiece com BERT Multilíngue")
print("=" * 60)

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

frase = "Os hiper-parâmetros do transformer são inconstitucionalmente difíceis de ajustar."
tokens = tokenizer.tokenize(frase)

print(f"\nFrase original:")
print(f"  {frase}")
print(f"\nTokens gerados pelo WordPiece (bert-base-multilingual-cased):")
print(f"  {tokens}")
print(f"\nTotal de tokens: {len(tokens)}")
