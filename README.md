# Projeto 2 — C11 / Análise de Dados

**Análise e Previsão de Séries Temporais: Preço do Petróleo Brent (1987–2022)**

Este repositório implementa o Projeto 2 da disciplina **C111/C11 – Análise de Dados** (Prof. Flávio Henrique Madureira Bergamini — Inatel), estruturado seguindo boas práticas de engenharia de software para Ciência de Dados: arquitetura modular (`src/`), suíte de testes automatizados (`tests/`), reprodutibilidade via `pyproject.toml`, gráficos prontos para apresentação (`reports/figures/`) e um Jupyter Notebook completo e executado (`notebooks/analise_series_temporais_brent.ipynb`) respondendo a todas as perguntas do enunciado.

---

## Arquitetura do Projeto

```text
Projeto2-C11/
├── BrentOilPrices.csv                          # Dataset original (EIA / Kaggle, 1987–2022)
├── docs/                                       # Enunciado e template de apresentação da disciplina
├── .python-version                             # Versão do Python gerenciada pelo uv
├── pyproject.toml                              # Metadados, dependências, grupos (PEP 735) e pytest
├── uv.lock                                     # Lockfile determinístico gerado pelo uv
├── src/
│   └── brent_ts/                               # Pacote Python modular e reutilizável
│       ├── __init__.py                         # Interface pública do pacote
│       ├── config.py                           # Configurações globais e eventos históricos
│       ├── data_loader.py                      # Ingestão, parsing de datas mistas, validação e reamostragem
│       ├── decomposition.py                    # Decomposição STL/Clássica, força F_T/F_S, ADF e KPSS
│       ├── forecasting.py                      # Split temporal, métricas, ARIMA, Holt-Winters, CV e previsão futura
│       └── visualization.py                    # Gráficos padronizados de alta resolução
├── notebooks/
│   └── analise_series_temporais_brent.ipynb    # Notebook principal executado respondendo todo o enunciado
├── tests/                                      # Suíte de testes unitários e de integração (pytest)
│   ├── conftest.py
│   ├── test_data_loader.py
│   ├── test_decomposition.py
│   ├── test_forecasting.py
│   └── test_visualization.py
└── reports/
    └── figures/                                # Figuras PNG de alta resolução prontas para os slides
```

---

## Como Executar

### 1. Sincronizar o ambiente com `uv`

O projeto usa `uv` com `pyproject.toml` (grupos de dependências PEP 735) e `uv.lock` para criar e manter o ambiente virtual (`.venv`) de forma determinística:

```bash
uv sync
```

### 2. Rodar os testes automatizados

```bash
uv run pytest --cov=brent_ts --cov-report=term-missing
```

### 3. Abrir ou reexecutar o Jupyter Notebook

```bash
uv run jupyter lab notebooks/analise_series_temporais_brent.ipynb
```

Para reexecutar via linha de comando (gerando novamente todas as saídas e gráficos):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/analise_series_temporais_brent.ipynb
```

---

## Resumo das Respostas ao Enunciado

| Pergunta do Enunciado  | Diagnóstico Fundamentado                                                                                                                                                                                                                                           |
| :--------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Tendência**          | **Sim** — tendência crescente de longo prazo (+US 2,32/ano em média, $F_T = 0{,}91$), porém **não-linear e estocástica** ($I(1)$ comprovada por ADF e KPSS).                                                                                                       |
| **Sazonalidade**       | **Não significativa** — $F_S \approx 0{,}00$ e teste de Kruskal-Wallis entre os meses do calendário com $p = 1{,}00$.                                                                                                                                              |
| **Ciclos**             | **Sim** — ciclos econômicos e geopolíticos irregulares (3 a 10 anos): Guerra do Golfo (1990), Crise Asiática (1998), Superciclo/Crise Global (2008), Primavera Árabe (2011–2014), Boom do *Shale Oil* (2014–2016), COVID-19 (2020) e Guerra Rússia-Ucrânia (2022). |
| **Método Recomendado** | **ARIMA(p, 1, q)** (metodologia Box-Jenkins), aderente à natureza $I(1)$ sem sazonalidade, parcimonioso na validação cruzada temporal multi-janela e com intervalos de confiança analíticos calibrados.                                                            |
