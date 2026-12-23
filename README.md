# ldp-energy

Código da dissertação de mestrado de Felipe Gordiano Ramos (PPGEEL/UFSC, 2026): uma avaliação, com controle de vazamento de informação, de um pipeline de machine learning financeiro no contrato forward A+1 (entrega no ano seguinte) de energia elétrica do Brasil.

A pergunta é se os fundamentos públicos do sistema hidrotérmico (afluência, armazenamento, carga e intercâmbio) ajudam a prever o que acontece com o preço A+1 depois de um evento candidato à transição de regime. **Na especificação principal, a resposta é que não há evidência disso**: o modelo parece bom dentro da amostra e fica no nível do acaso fora dela.

> **Os preços A+1 deste repositório são sintéticos.** Os preços reais usados na dissertação são proprietários e não estão aqui. Por isso, a demonstração mostra o pipeline funcionando, mas não reproduz os resultados da dissertação.

## O modelo em sete etapas

1. **Série contínua.** Os retornos do preço A+1 são encadeados dentro de cada contrato, e o retorno na rolagem anual é zerado.
2. **Diferenciação fracionária.** A série em log é diferenciada com a menor ordem que a torna estacionária no treino (teste de Dickey-Fuller aumentado), para preservar o máximo de memória.
3. **Filtro autorregressivo.** Um AR, com ordem escolhida pelo BIC no treino, separa o que é previsível pelo próprio passado. O que sobra é o resíduo.
4. **Eventos (CUSUM).** Um evento é marcado quando a soma acumulada dos resíduos passa de um limiar τ, em desvios-padrão. É uma regra de amostragem, e não a prova de uma mudança de regime.
5. **Rótulo (três barreiras).** Cada evento recebe um rótulo binário: o movimento que o disparou continuou ou não, conforme a primeira barreira atingida (duas de preço e uma de tempo).
6. **Classificador.** Uma floresta aleatória usa só os fundamentos, no nível atual e em cinco defasagens, com pesos para eventos sobrepostos e seleção de regressores por permutação.
7. **Avaliação.** A calibração usa validação cruzada purgada e com embargo. O desempenho é medido em um teste cronológico e em um walk-forward, com comparadores nos mesmos eventos e intervalos por bootstrap em blocos.

### Especificação principal

| Item | Valor |
| -- | -- |
| Amostra | 1.358 dias com preço, de abril de 2018 a agosto de 2025 |
| Divisão | 70% iniciais para treino, 30% finais para teste |
| Eventos | 319 no treino e 162 no teste (τ = 1) |
| Horizonte do rótulo | 5 dias com preço |
| Regressores | 96: 16 fundamentos, cada um no nível atual e em 5 defasagens |
| Validação cruzada | 2 folds, com embargo de 10 linhas |
| Floresta | 300 árvores, com busca em 16 combinações de hiperparâmetros |

As constantes estão na classe `Config`, em [`code/pipeline.py`](code/pipeline.py).

## Resultados da dissertação

A medida é a AUC (área sob a curva ROC): 0,5 é o acaso e 1 é a separação perfeita. Entre colchetes, o intervalo de confiança de 95%.

| Avaliação | AUC |
| -- | -- |
| Dentro da amostra (floresta com todos os regressores) | 0,858 [0,821; 0,893] |
| Teste cronológico | 0,550 [0,455; 0,645] |
| Walk-forward (dentro dos folds) | 0,484 [0,409; 0,562] |

- Fora da amostra, os dois intervalos contêm 0,5. No teste cronológico, também contêm os de uma regressão logística e de duas florestas que usam os fundamentos; o de uma regra que repete o passado (sem mudança) fica abaixo de 0,5, o que a dissertação lê como uma relação instável.
- Entre as variações testadas, duas têm intervalo acima de 0,5: o limiar τ = 1,5 e o horizonte de 3 dias. A maioria não tem.
- A amostra não permite distinguir um sinal ausente de um sinal fraco.

A lição prática: em mercados pouco líquidos, acertar dentro da amostra não é evidência de previsibilidade.

**Este código não é uma regra de negociação** nem prevê o nível do preço. Qualquer uso em decisões de contratação exigiria antes uma validação em tempo real.

## O que há no repositório

| Caminho | Conteúdo |
| -- | -- |
| `code/run.py` | linha de comando, autotestes e gerador dos dados sintéticos |
| `code/pipeline.py` | série contínua, filtros, eventos, rótulos e leitura dos dados |
| `code/models.py` | floresta, comparadores, validação cruzada e walk-forward |
| `code/inference.py` | AUC e bootstrap em blocos |
| `code/report.py` | tabelas e figuras |
| `data/synthetic_demo_matrix.csv` | tabela de exemplo, com preços A+1 e spot **sintéticos** e fundamentos reais do ONS |
| `data/public_series.csv` | 16 séries diárias do ONS, de 1º de janeiro de 2018 a 4 de agosto de 2025 |
| `data/DATA_DICTIONARY.md` | dicionário das colunas (em inglês) |

### Como o A+1 sintético é gerado

O preço A+1 é um passeio aleatório em log com volatilidade agrupada, GARCH(1,1), e saltos artificiais nas rolagens anuais. Ele é sorteado sem nenhuma relação com os fundamentos, em 1.358 dias úteis escolhidos ao acaso. Como não há sinal a encontrar, a AUC fora da amostra deve ficar em torno de 0,5, o que faz da demonstração também um teste contra vazamento. Com parâmetros reduzidos e um só sorteio, ela pode se afastar um pouco desse valor.

## Como rodar

É preciso ter o Python 3.12.

```bash
git clone https://github.com/ledegenbtc/ldp-energy.git
cd ldp-energy
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cd code
python run.py --demo --quick
```

A demonstração leva de um a poucos minutos, conforme a máquina, termina com `DONE ok` e grava tabelas, figuras e `results.json` em `results/demo/`. No Windows, crie o ambiente com `py -3.12 -m venv .venv` e ative-o com `.venv\Scripts\activate`. Em algumas versões do Python 3.12, aparecem no fim avisos `ChildProcessError` de `ResourceTracker`; eles não afetam os resultados.

| Opção | Efeito |
| -- | -- |
| `--demo` | usa os preços sintéticos |
| `--quick` | parâmetros menores, para um teste rápido |
| `--selfcheck` | roda só os autotestes |
| `--input CAMINHO --lenient` | usa a sua própria planilha |
| `--help` | lista todas as opções |

## Como usar os seus dados

Monte uma planilha `.xlsx` com as 21 colunas descritas em [`data/DATA_DICTIONARY.md`](data/DATA_DICTIONARY.md), no formato de `data/synthetic_demo_matrix.csv`, e rode, na pasta `code/`:

```bash
python run.py --input ../../minha_planilha.xlsx --lenient
```

- Uma linha por dia com preço, em ordem crescente, sem células vazias e com pelo menos 300 linhas.
- A linha do dia t traz os fundamentos do dia t-1. O código não faz esse deslocamento nem o confere.
- A primeira linha de cada ano é tratada como a rolagem do contrato.
- O `--lenient` é necessário porque a verificação dos preços reais da dissertação não faz parte deste repositório.
- Se os preços forem confidenciais, guarde a planilha fora desta pasta e não compartilhe nada de `results/`, que permite reconstruí-los.

## Como citar

- **Dissertação:** GORDIANO RAMOS, Felipe. *Eventos candidatos à transição de regime no mercado forward de energia elétrica brasileiro: uma avaliação quantitativa baseada em fundamentos do sistema hidrotérmico*. Dissertação (Mestrado em Engenharia Elétrica), Universidade Federal de Santa Catarina, Florianópolis. Defendida em 21 de dezembro de 2026. Orientador: Erlon Cristian Finardi. Coorientador: Sérgio Luciano Ávila.
- **Código e dados:** GORDIANO RAMOS, Felipe. *Leakage-controlled evaluation of a financial machine-learning pipeline on electricity forward prices*. Versão 1.0.0. Zenodo, 2026. <https://doi.org/10.5281/zenodo.23486654>

O código e os dados são idênticos aos da versão 1.0.0 no Zenodo. Nos comentários do código e no dicionário de dados, "the article" é um manuscrito em inglês, ainda não publicado, com os mesmos resultados da dissertação.

## Licença e fontes

O código está sob a licença MIT ([`LICENSE`](LICENSE)). As séries de fundamentos são do [portal de dados abertos do ONS](https://dados.ons.org.br/), sob licença Creative Commons Atribuição, e continuam sob esses termos.

Dúvidas e erros: abra uma [issue](https://github.com/ledegenbtc/ldp-energy/issues). Autor: Felipe Gordiano Ramos, ORCID [0009-0008-0470-8213](https://orcid.org/0009-0008-0470-8213).
