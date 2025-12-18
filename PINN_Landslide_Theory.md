# Análise de Risco de Deslizamento com PINN

## Integração: Modelo de Talude Infinito + Equação de Richards

---

## 1. Fundamentação Teórica

### 1.1 Modelo de Talude Infinito

O modelo de talude infinito é amplamente utilizado para análise de estabilidade de encostas com superfícies de ruptura rasas e paralelas à superfície do terreno. O Fator de Segurança (FS) é dado por:

$$FS = \frac{c' + [\gamma z \cos^2(\theta) - u]\tan(\phi')}{\gamma z \sin(\theta)\cos(\theta)}$$

**Onde:**
- $c'$ = coesão efetiva do solo [kPa]
- $\gamma$ = peso específico do solo [kN/m³]
- $z$ = profundidade da superfície de ruptura [m]
- $\theta$ = ângulo de inclinação da encosta [radianos]
- $u$ = poropressão [kPa]
- $\phi'$ = ângulo de atrito interno efetivo [radianos]

**Interpretação do FS:**
- FS > 1.5: Estável
- 1.0 < FS ≤ 1.5: Marginalmente estável (crítico)
- FS ≤ 1.0: Instável (ruptura iminente ou em progresso)

### 1.2 Equação de Richards (Infiltração)

A equação de Richards descreve o fluxo de água não saturado em meios porosos:

$$\frac{\partial \theta}{\partial t} = \frac{\partial}{\partial z} \left[K(\theta) \left(\frac{\partial h}{\partial z} + 1\right) \right]$$

**Onde:**
- $\theta$ = conteúdo volumétrico de água [-]
- $t$ = tempo [s]
- $z$ = coordenada vertical (positiva para baixo) [m]
- $K(\theta)$ = condutividade hidráulica [m/s]
- $h$ = carga de pressão (sucção/pressão) [m]

### 1.3 Acoplamento Hidromecânico

A conexão entre as duas equações é feita através da **poropressão**:

$$u = \gamma_w \cdot h$$

**Onde:**
- $\gamma_w$ = peso específico da água (9.81 kN/m³)
- $h$ = carga de pressão (positiva abaixo do nível freático)

**Fluxo de acoplamento:**
```
Precipitação → Infiltração (Richards) → Aumento de θ → Aumento de h → Aumento de u → Redução de FS
```

---

## 2. Relações Constitutivas

### 2.1 Modelo de van Genuchten

A relação entre conteúdo de água e sucção é dada por:

$$\theta(h) = \theta_r + \frac{\theta_s - \theta_r}{[1 + (\alpha|h|)^n]^m}$$

**Onde:**
- $\theta_s$ = conteúdo de água saturado
- $\theta_r$ = conteúdo de água residual
- $\alpha$ = parâmetro de escala [1/m]
- $n$ = parâmetro de forma
- $m = 1 - 1/n$

### 2.2 Modelo de Mualem-van Genuchten (Condutividade)

$$K(\theta) = K_{sat} \cdot S_e^{0.5} \cdot \left[1 - (1 - S_e^{1/m})^m\right]^2$$

**Onde:**
- $K_{sat}$ = condutividade hidráulica saturada
- $S_e = \frac{\theta - \theta_r}{\theta_s - \theta_r}$ = saturação efetiva

---

## 3. Arquitetura da PINN

### 3.1 Estrutura da Rede

```
┌─────────────────────────────────────────────────────────────────┐
│                    PINN - Landslide Risk                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ENTRADA (8 features)                                           │
│  ├── lat, lon (localização)                                     │
│  ├── chuva_24h, chuva_72h, intensidade_max, dias_chuva          │
│  ├── declividade_graus                                          │
│  └── dist_rio_m                                                 │
│                                                                 │
│  ┌──────────────────┐                                           │
│  │   HYDRO_NET      │──→ θ (conteúdo de água)                   │
│  │   [64→128→128→64]│──→ h (carga de pressão)                   │
│  └──────────────────┘                                           │
│           │                                                     │
│           ▼                                                     │
│  ┌──────────────────┐                                           │
│  │    FS_NET        │──→ FS (Fator de Segurança)                │
│  │   [64→128→128→64]│                                           │
│  └──────────────────┘                                           │
│           │                                                     │
│           ▼                                                     │
│  ┌──────────────────┐                                           │
│  │   RISK_NET       │──→ P(baixo), P(médio), P(alto)            │
│  │     [32→16→3]    │                                           │
│  └──────────────────┘                                           │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Função de Perda Physics-Informed

$$\mathcal{L}_{total} = \mathcal{L}_{data} + \lambda_{physics}\mathcal{L}_{physics} + \lambda_{bc}\mathcal{L}_{bc}$$

**Componentes:**

1. **Perda de Dados** ($\mathcal{L}_{data}$):
   - Cross-entropy para classificação de risco
   - Baseada nos rótulos de deslizamento e inundação

2. **Perda Física** ($\mathcal{L}_{physics}$):
   - Consistência FS: $||FS_{pred} - FS_{fisico}||^2$
   - Relação van Genuchten: $||h_{pred} - h(\theta)||^2$
   - Resíduo de Richards simplificado

3. **Condições de Contorno** ($\mathcal{L}_{bc}$):
   - Limites físicos de θ: $\theta_r \leq \theta \leq \theta_s$
   - Penalização de FS < 1 onde há deslizamento observado

---

## 4. Fluxo de Decisão Rápida

### 4.1 Pipeline de Inferência

```
Dados de Entrada (sensores, satélite)
        │
        ▼
┌───────────────────┐
│  Normalização     │
└───────────────────┘
        │
        ▼
┌───────────────────┐
│   PINN Forward    │ ←── < 10 ms por amostra
└───────────────────┘
        │
        ├──→ θ (conteúdo de água)
        ├──→ h (carga de pressão)  
        ├──→ u = γw·h (poropressão)
        ├──→ FS (fator de segurança)
        └──→ Classe de Risco (0, 1, 2)
        │
        ▼
┌───────────────────┐
│   Sistema de      │
│   Alerta          │
└───────────────────┘
```

### 4.2 Critérios de Alerta

| Classe | FS | Ação |
|--------|-----|------|
| BAIXO | > 1.5 | Monitoramento normal |
| MÉDIO | 1.0 - 1.5 | Alerta preventivo |
| ALTO | ≤ 1.0 | Evacuação imediata |

---

## 5. Parâmetros Típicos do Solo

### 5.1 Solos Tropicais (Brasil)

| Parâmetro | Símbolo | Valor Típico | Unidade |
|-----------|---------|--------------|---------|
| Coesão efetiva | c' | 5 - 20 | kPa |
| Ângulo de atrito | φ' | 25 - 35 | graus |
| Peso específico | γ | 16 - 20 | kN/m³ |
| K saturado | K_sat | 10⁻⁵ - 10⁻⁶ | m/s |
| θ saturado | θ_s | 0.40 - 0.50 | - |
| θ residual | θ_r | 0.05 - 0.15 | - |

### 5.2 Parâmetros van Genuchten (Solos Brasileiros)

| Tipo de Solo | α (1/m) | n |
|--------------|---------|---|
| Argiloso | 0.2 - 0.5 | 1.2 - 1.4 |
| Silte-argiloso | 0.3 - 0.8 | 1.3 - 1.6 |
| Arenoso | 1.0 - 3.0 | 1.8 - 2.5 |

---

## 6. Uso da Implementação

### 6.1 Carregar Dados Reais

```python
import pandas as pd
from pinn_landslide_risk import LandslideRiskAnalyzer

# Carregar seus dados
df = pd.read_csv('seu_arquivo.csv')

# Verificar colunas necessárias
required = ['data_ref', 'lat', 'lon', 'chuva_24h_mm', 'chuva_72h_mm',
            'intensidade_max_mm_h', 'dias_chuva', 'declividade_graus',
            'dist_rio_m', 'rotulo_deslizamento', 'rotulo_inundacao']
```

### 6.2 Treinar o Modelo

```python
# Inicializar analisador
analyzer = LandslideRiskAnalyzer({
    'epochs': 200,
    'learning_rate': 1e-3,
    'lambda_physics': 0.15,  # Peso das restrições físicas
    'batch_size': 64
})

# Preprocessar
X, targets = analyzer.preprocess_data(df)

# Construir e treinar
analyzer.build_model(input_dim=8)
history = analyzer.train(X, targets, val_split=0.2)
```

### 6.3 Fazer Predições

```python
# Predições
predictions = analyzer.predict(X)

# Gerar relatório
report = analyzer.generate_risk_report(df, predictions)

# Filtrar áreas críticas
areas_criticas = report[report['classe_risco'] == 'ALTO']
print(areas_criticas[['lat', 'lon', 'FS_fisico', 'prob_alto']])
```

---

## 7. Vantagens da Abordagem PINN

1. **Incorporação de Conhecimento Físico**: As equações governantes restringem o espaço de soluções, melhorando a generalização.

2. **Menor Necessidade de Dados**: A física embedded reduz a quantidade de dados necessários para treinamento.

3. **Interpretabilidade**: Os outputs (θ, h, u, FS) têm significado físico claro.

4. **Velocidade**: Inferência em milissegundos, adequada para decisões em tempo real.

5. **Consistência Física**: Predições respeitam as leis físicas fundamentais.

---

## 8. Limitações e Considerações

- O modelo assume talude infinito (válido para z << L da encosta)
- Simplificação da equação de Richards para estado quasi-estacionário
- Parâmetros do solo devem ser calibrados para cada região
- Não considera efeitos 3D ou heterogeneidades do solo

---

## Referências

1. Iverson, R.M. (2000). Landslide triggering by rain infiltration. Water Resources Research.
2. Lu, N. & Godt, J. (2008). Infinite slope stability under steady unsaturated seepage conditions. Water Resources Research.
3. Raissi, M. et al. (2019). Physics-informed neural networks. Journal of Computational Physics.
4. van Genuchten, M.T. (1980). A closed-form equation for predicting the hydraulic conductivity of unsaturated soils.
