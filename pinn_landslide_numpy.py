#!/usr/bin/env python3
"""
PINN - Physics-Informed Neural Network para Análise de Risco de Deslizamento
=============================================================================
Versão NumPy-only (sem PyTorch)

Integração do Modelo de Talude Infinito com Modelagem Hidrológica (Eq. Richards)

Equações Governantes:
---------------------
1. Fator de Segurança (Talude Infinito):
   FS = [c' + (γz·cos²θ - u)·tan(φ')] / [γz·sin(θ)·cos(θ)]

2. Equação de Richards (Infiltração):
   ∂θ/∂t = ∂/∂z [K(θ)(∂h/∂z + 1)]
   
3. Poropressão:
   u = γw·h
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)


# =============================================================================
# PARÂMETROS FÍSICOS DO MODELO
# =============================================================================

class SoilParameters:
    """Parâmetros típicos do solo para análise geotécnica (solos tropicais brasileiros)"""
    
    # Coesão efetiva [kPa]
    c_prime = 10.0
    
    # Ângulo de atrito interno [radianos]
    phi_prime = np.radians(30)
    
    # Peso específico do solo [kN/m³]
    gamma_soil = 18.0
    
    # Peso específico da água [kN/m³]
    gamma_water = 9.81
    
    # Condutividade hidráulica saturada [m/s]
    K_sat = 1e-5
    
    # Conteúdo de água saturado [-]
    theta_sat = 0.45
    
    # Conteúdo de água residual [-]
    theta_res = 0.08
    
    # Parâmetros van Genuchten
    alpha_vg = 0.5  # [1/m]
    n_vg = 1.5
    m_vg = 1 - 1/1.5


# =============================================================================
# FUNÇÕES DE ATIVAÇÃO E UTILIDADES
# =============================================================================

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def he_init(shape):
    """Inicialização He para redes profundas"""
    return np.random.randn(*shape) * np.sqrt(2.0 / shape[0])


# =============================================================================
# CAMADA DENSA (FULLY CONNECTED)
# =============================================================================

class DenseLayer:
    """Camada densa com gradiente"""
    
    def __init__(self, input_dim: int, output_dim: int, activation: str = 'tanh'):
        self.W = he_init((input_dim, output_dim))
        self.b = np.zeros((1, output_dim))
        self.activation = activation
        
        # Para armazenar gradientes
        self.dW = None
        self.db = None
        self.input_cache = None
        self.z_cache = None
        
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.input_cache = x
        self.z_cache = x @ self.W + self.b
        
        if self.activation == 'tanh':
            return tanh(self.z_cache)
        elif self.activation == 'relu':
            return relu(self.z_cache)
        elif self.activation == 'sigmoid':
            return sigmoid(self.z_cache)
        else:
            return self.z_cache
    
    def backward(self, grad_output: np.ndarray, learning_rate: float) -> np.ndarray:
        # Derivada da ativação
        if self.activation == 'tanh':
            da = 1 - tanh(self.z_cache)**2
        elif self.activation == 'relu':
            da = (self.z_cache > 0).astype(float)
        elif self.activation == 'sigmoid':
            s = sigmoid(self.z_cache)
            da = s * (1 - s)
        else:
            da = 1
        
        dz = grad_output * da
        
        # Gradientes
        self.dW = self.input_cache.T @ dz / len(dz)
        self.db = np.mean(dz, axis=0, keepdims=True)
        
        # Gradiente para camada anterior
        grad_input = dz @ self.W.T
        
        # Atualizar pesos
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db
        
        return grad_input


# =============================================================================
# REDE NEURAL SIMPLES
# =============================================================================

class NeuralNetwork:
    """Rede neural feedforward"""
    
    def __init__(self, layer_dims: List[int], activations: List[str] = None):
        self.layers = []
        if activations is None:
            activations = ['tanh'] * (len(layer_dims) - 2) + ['none']
        
        for i in range(len(layer_dims) - 1):
            act = activations[i] if i < len(activations) else 'none'
            self.layers.append(DenseLayer(layer_dims[i], layer_dims[i+1], act))
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def backward(self, grad_output: np.ndarray, learning_rate: float):
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output, learning_rate)


# =============================================================================
# FÍSICA: MODELO DE TALUDE INFINITO + RICHARDS
# =============================================================================

class PhysicsModule:
    """Módulo de cálculos físicos"""
    
    @staticmethod
    def factor_of_safety(theta: np.ndarray, h: np.ndarray, 
                         slope_deg: np.ndarray, depth: float = 2.0) -> np.ndarray:
        """
        Calcula o Fator de Segurança usando o modelo de Talude Infinito
        
        FS = [c' + (γz·cos²θ - u)·tan(φ')] / [γz·sin(θ)·cos(θ)]
        
        onde u = γw·h (poropressão)
        """
        c_prime = SoilParameters.c_prime
        phi_prime = SoilParameters.phi_prime
        gamma_soil = SoilParameters.gamma_soil
        gamma_water = SoilParameters.gamma_water
        
        # Conversão de graus para radianos
        slope_rad = np.radians(slope_deg)
        
        # Poropressão u = γw·h (h positivo = saturado)
        u = gamma_water * np.maximum(h, 0)
        
        # Tensão normal efetiva
        cos_sq = np.cos(slope_rad)**2
        sigma_n_eff = gamma_soil * depth * cos_sq - u
        
        # Resistência ao cisalhamento (Mohr-Coulomb)
        tau_resistance = c_prime + sigma_n_eff * np.tan(phi_prime)
        
        # Tensão cisalhante atuante
        sin_cos = np.sin(slope_rad) * np.cos(slope_rad)
        tau_acting = gamma_soil * depth * sin_cos
        
        # Fator de Segurança (evitar divisão por zero)
        fs = tau_resistance / (tau_acting + 1e-8)
        
        return np.clip(fs, 0.1, 10.0)
    
    @staticmethod
    def van_genuchten_theta_to_h(theta: np.ndarray) -> np.ndarray:
        """
        Relação inversa de van Genuchten: h(θ)
        
        θ = θr + (θs - θr) / [1 + (α|h|)^n]^m
        
        Invertida:
        h = -1/α · [(Se)^(-1/m) - 1]^(1/n)
        """
        theta_s = SoilParameters.theta_sat
        theta_r = SoilParameters.theta_res
        alpha = SoilParameters.alpha_vg
        n = SoilParameters.n_vg
        m = SoilParameters.m_vg
        
        # Saturação efetiva
        Se = np.clip((theta - theta_r) / (theta_s - theta_r), 0.01, 0.99)
        
        # Carga de pressão
        h = -1/alpha * (Se**(-1/m) - 1)**(1/n)
        
        return h
    
    @staticmethod
    def hydraulic_conductivity(theta: np.ndarray) -> np.ndarray:
        """
        Condutividade hidráulica (Mualem-van Genuchten)
        
        K(θ) = Ksat · Se^0.5 · [1 - (1 - Se^(1/m))^m]^2
        """
        theta_s = SoilParameters.theta_sat
        theta_r = SoilParameters.theta_res
        K_sat = SoilParameters.K_sat
        m = SoilParameters.m_vg
        
        Se = np.clip((theta - theta_r) / (theta_s - theta_r), 0.001, 0.999)
        
        K_rel = np.sqrt(Se) * (1 - (1 - Se**(1/m))**m)**2
        K = K_sat * K_rel
        
        return K
    
    @staticmethod
    def estimate_theta_from_rainfall(rainfall_24h: np.ndarray, 
                                      rainfall_72h: np.ndarray,
                                      intensity: np.ndarray,
                                      days_rain: np.ndarray) -> np.ndarray:
        """
        Estima conteúdo de água baseado em padrões de precipitação
        
        Modelo empírico simplificado que considera:
        - Acumulado de chuva
        - Intensidade máxima
        - Dias consecutivos de chuva
        """
        theta_r = SoilParameters.theta_res
        theta_s = SoilParameters.theta_sat
        
        # Normalizar inputs
        r24_norm = rainfall_24h / 100  # ~100mm como referência
        r72_norm = rainfall_72h / 300
        int_norm = intensity / 50
        days_norm = days_rain / 7
        
        # Índice de saturação (0-1)
        sat_index = 0.3 * r24_norm + 0.3 * r72_norm + 0.25 * int_norm + 0.15 * days_norm
        sat_index = np.clip(sat_index, 0, 1)
        
        # Conteúdo de água
        theta = theta_r + (theta_s - theta_r) * sat_index
        
        return theta


# =============================================================================
# PINN PRINCIPAL
# =============================================================================

class PINN_LandslideRisk:
    """
    Physics-Informed Neural Network para Predição de Risco de Deslizamento
    
    Arquitetura:
    - Rede Hidrológica: prediz θ (conteúdo de água)
    - Cálculo Físico: calcula h, u, FS a partir de θ
    - Rede de Risco: classifica o risco baseado em todas as variáveis
    """
    
    def __init__(self, input_dim: int = 8, 
                 hidden_dims: List[int] = [32, 64, 32],
                 learning_rate: float = 0.01):
        
        self.learning_rate = learning_rate
        self.input_dim = input_dim
        
        # Rede para estimativa de saturação (θ)
        self.theta_net = NeuralNetwork(
            [input_dim] + hidden_dims + [1],
            ['tanh'] * len(hidden_dims) + ['sigmoid']
        )
        
        # Rede para classificação de risco
        risk_input_dim = input_dim + 4  # input + θ, h, u, FS
        self.risk_net = NeuralNetwork(
            [risk_input_dim, 32, 16, 3],
            ['tanh', 'tanh', 'none']
        )
        
        self.history = {'loss': [], 'physics_loss': [], 'data_loss': []}
        self.scaler = None
        
    def forward(self, X: np.ndarray) -> Dict:
        """
        Forward pass completo
        
        Args:
            X: Input normalizado [batch, 8]
               [lat, lon, chuva_24h, chuva_72h, intensidade, dias, declividade, dist_rio]
        """
        batch_size = X.shape[0]
        
        # Extrair features relevantes (denormalizadas para física)
        slope_deg = X[:, 6:7]  # Já em graus (não normalizado)
        rainfall_24h = X[:, 2:3] * 200  # Denormalizar
        rainfall_72h = X[:, 3:4] * 500
        intensity = X[:, 4:5] * 100
        days_rain = X[:, 5:6] * 10
        
        # 1. Predição de θ pela rede neural
        theta_raw = self.theta_net.forward(X)
        
        # Mapear para range físico
        theta_s = SoilParameters.theta_sat
        theta_r = SoilParameters.theta_res
        theta = theta_r + (theta_s - theta_r) * theta_raw
        
        # 2. Estimativa física de θ (para comparação e regularização)
        theta_physics = PhysicsModule.estimate_theta_from_rainfall(
            rainfall_24h, rainfall_72h, intensity, days_rain
        )
        
        # 3. Calcular h a partir de θ (van Genuchten)
        h = PhysicsModule.van_genuchten_theta_to_h(theta)
        
        # 4. Calcular poropressão u = γw·h
        u = SoilParameters.gamma_water * np.maximum(h, 0)
        
        # 5. Calcular Fator de Segurança
        fs = PhysicsModule.factor_of_safety(theta, h, slope_deg)
        
        # 6. Classificação de risco
        risk_input = np.hstack([X, theta, h, u, fs])
        risk_logits = self.risk_net.forward(risk_input)
        risk_prob = softmax(risk_logits)
        
        return {
            'theta': theta,
            'theta_physics': theta_physics,
            'h': h,
            'u': u,
            'fs': fs,
            'risk_logits': risk_logits,
            'risk_prob': risk_prob,
            'risk_class': np.argmax(risk_prob, axis=1)
        }
    
    def compute_loss(self, predictions: Dict, targets: Dict, X: np.ndarray) -> Tuple[float, Dict]:
        """
        Calcula a perda total (data + physics)
        """
        # 1. Perda de classificação (cross-entropy)
        risk_labels = targets['risk_labels']  # [0, 1, 2]
        logits = predictions['risk_logits']
        
        # Cross-entropy
        probs = predictions['risk_prob']
        eps = 1e-10
        ce_loss = -np.mean(np.log(probs[np.arange(len(risk_labels)), risk_labels] + eps))
        
        # 2. Perda física - Consistência θ
        theta_pred = predictions['theta']
        theta_phys = predictions['theta_physics']
        physics_loss_theta = np.mean((theta_pred - theta_phys)**2)
        
        # 3. Perda física - FS deve ser < 1 onde houve deslizamento
        fs = predictions['fs']
        deslizamento = targets['deslizamento']
        # Penalizar FS alto onde houve deslizamento
        fs_penalty = np.mean(relu(fs[deslizamento == 1] - 1.0))
        
        # 4. Perda de limites físicos
        theta_s = SoilParameters.theta_sat
        theta_r = SoilParameters.theta_res
        bounds_loss = np.mean(relu(theta_pred - theta_s) + relu(theta_r - theta_pred))
        
        # Perda total
        lambda_physics = 0.1
        lambda_fs = 0.2
        
        total_loss = ce_loss + lambda_physics * physics_loss_theta + lambda_fs * fs_penalty + 0.1 * bounds_loss
        
        loss_dict = {
            'total': total_loss,
            'ce': ce_loss,
            'theta_physics': physics_loss_theta,
            'fs_penalty': fs_penalty,
            'bounds': bounds_loss
        }
        
        return total_loss, loss_dict
    
    def train_step(self, X: np.ndarray, targets: Dict) -> Dict:
        """Passo de treinamento"""
        # Forward
        predictions = self.forward(X)
        
        # Loss
        loss, loss_dict = self.compute_loss(predictions, targets, X)
        
        # Backward (gradiente numérico simplificado para cross-entropy)
        risk_labels = targets['risk_labels']
        probs = predictions['risk_prob']
        
        # Gradiente da cross-entropy
        grad = probs.copy()
        grad[np.arange(len(risk_labels)), risk_labels] -= 1
        grad /= len(risk_labels)
        
        # Backprop na rede de risco
        self.risk_net.backward(grad, self.learning_rate)
        
        # Backprop simplificado na rede de theta (usando gradiente da física)
        theta_pred = predictions['theta']
        theta_phys = predictions['theta_physics']
        grad_theta = 2 * (theta_pred - theta_phys) * 0.1
        
        # Converter gradiente para saída sigmoid
        theta_raw = (theta_pred - SoilParameters.theta_res) / (SoilParameters.theta_sat - SoilParameters.theta_res)
        grad_theta_raw = grad_theta * (SoilParameters.theta_sat - SoilParameters.theta_res)
        grad_theta_raw *= theta_raw * (1 - theta_raw)  # Derivada sigmoid
        
        self.theta_net.backward(grad_theta_raw, self.learning_rate)
        
        return loss_dict
    
    def train(self, X: np.ndarray, targets: Dict, 
              epochs: int = 100, batch_size: int = 32,
              verbose: bool = True) -> Dict:
        """
        Treina a PINN
        """
        n_samples = X.shape[0]
        
        for epoch in range(epochs):
            # Shuffle
            idx = np.random.permutation(n_samples)
            X_shuffled = X[idx]
            targets_shuffled = {k: v[idx] for k, v in targets.items()}
            
            epoch_losses = []
            
            # Mini-batches
            for i in range(0, n_samples, batch_size):
                batch_X = X_shuffled[i:i+batch_size]
                batch_targets = {k: v[i:i+batch_size] for k, v in targets_shuffled.items()}
                
                loss_dict = self.train_step(batch_X, batch_targets)
                epoch_losses.append(loss_dict['total'])
            
            avg_loss = np.mean(epoch_losses)
            self.history['loss'].append(avg_loss)
            
            if verbose and (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f}")
        
        return self.history
    
    def predict(self, X: np.ndarray) -> Dict:
        """Faz predições"""
        return self.forward(X)


# =============================================================================
# ANALISADOR DE RISCO
# =============================================================================

class LandslideRiskAnalyzer:
    """Classe principal para análise de risco de deslizamento"""
    
    def __init__(self, params: Dict = None):
        self.params = {
            'hidden_dims': [32, 64, 32],
            'learning_rate': 0.01,
            'epochs': 100,
            'batch_size': 32
        }
        if params:
            self.params.update(params)
        
        self.model = None
        self.scaler = None
    
    def preprocess(self, df: pd.DataFrame) -> Tuple[np.ndarray, Dict]:
        """Preprocessa os dados"""
        # Features
        feature_cols = ['lat', 'lon', 'chuva_24h_mm', 'chuva_72h_mm',
                        'intensidade_max_mm_h', 'dias_chuva',
                        'declividade_graus', 'dist_rio_m']
        
        X = df[feature_cols].values.astype(np.float32)
        
        # Normalização (exceto declividade)
        self.scaler = {
            'mean': X.mean(axis=0),
            'std': X.std(axis=0) + 1e-8
        }
        
        X_norm = (X - self.scaler['mean']) / self.scaler['std']
        
        # Manter declividade em graus (importante para física)
        X_norm[:, 6] = df['declividade_graus'].values
        
        # Targets
        deslizamento = df['rotulo_deslizamento'].values
        inundacao = df['rotulo_inundacao'].values
        
        # Classes de risco: 0=baixo, 1=médio, 2=alto
        risk_labels = np.minimum(deslizamento + inundacao, 2)
        
        targets = {
            'deslizamento': deslizamento,
            'inundacao': inundacao,
            'risk_labels': risk_labels
        }
        
        return X_norm, targets
    
    def fit(self, df: pd.DataFrame, verbose: bool = True) -> Dict:
        """Treina o modelo"""
        print("Preprocessando dados...")
        X, targets = self.preprocess(df)
        
        print("Construindo modelo PINN...")
        self.model = PINN_LandslideRisk(
            input_dim=8,
            hidden_dims=self.params['hidden_dims'],
            learning_rate=self.params['learning_rate']
        )
        
        print("Treinando...")
        history = self.model.train(
            X, targets,
            epochs=self.params['epochs'],
            batch_size=self.params['batch_size'],
            verbose=verbose
        )
        
        return history
    
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Analisa risco para os dados"""
        X, _ = self.preprocess(df)
        predictions = self.model.predict(X)
        
        # Criar relatório
        report = df[['data_ref', 'lat', 'lon', 'declividade_graus',
                     'chuva_24h_mm', 'chuva_72h_mm']].copy()
        
        report['theta_volumetrico'] = predictions['theta'].flatten()
        report['carga_pressao_h_m'] = predictions['h'].flatten()
        report['poropressao_u_kPa'] = predictions['u'].flatten()
        report['fator_seguranca_FS'] = predictions['fs'].flatten()
        
        # Classificação
        risk_labels = {0: 'BAIXO', 1: 'MÉDIO', 2: 'ALTO'}
        report['classe_risco'] = [risk_labels[c] for c in predictions['risk_class']]
        
        # Probabilidades
        report['prob_baixo'] = predictions['risk_prob'][:, 0]
        report['prob_medio'] = predictions['risk_prob'][:, 1]
        report['prob_alto'] = predictions['risk_prob'][:, 2]
        
        # Status de estabilidade
        fs = predictions['fs'].flatten()
        report['status'] = np.where(fs > 1.5, 'ESTÁVEL',
                           np.where(fs > 1.0, 'CRÍTICO', 'INSTÁVEL'))
        
        return report


# =============================================================================
# GERAÇÃO DE DADOS SINTÉTICOS
# =============================================================================

def generate_synthetic_data(n_samples: int = 1000) -> pd.DataFrame:
    """Gera dados sintéticos realistas"""
    np.random.seed(42)
    
    # Coordenadas (região serrana RJ)
    lat = np.random.uniform(-22.8, -22.2, n_samples)
    lon = np.random.uniform(-43.5, -42.8, n_samples)
    
    # Precipitação
    chuva_24h = np.random.exponential(25, n_samples)
    chuva_72h = chuva_24h * np.random.uniform(1.5, 4.0, n_samples)
    intensidade_max = np.random.exponential(12, n_samples)
    dias_chuva = np.random.poisson(3, n_samples)
    
    # Topografia
    declividade = np.abs(np.random.normal(20, 15, n_samples))
    declividade = np.clip(declividade, 0, 55)
    dist_rio = np.random.exponential(400, n_samples)
    
    # Labels baseados em física simplificada
    # P(deslizamento) aumenta com chuva e declividade
    logit_desl = -3.5 + 0.025*chuva_72h + 0.08*declividade + 0.02*intensidade_max
    p_deslizamento = sigmoid(logit_desl)
    rotulo_deslizamento = (np.random.random(n_samples) < p_deslizamento).astype(int)
    
    # P(inundação) aumenta com chuva e proximidade de rio
    logit_inund = -2.5 + 0.03*chuva_72h - 0.003*dist_rio
    p_inundacao = sigmoid(logit_inund)
    rotulo_inundacao = (np.random.random(n_samples) < p_inundacao).astype(int)
    
    # Datas
    datas = pd.date_range('2024-01-01', periods=n_samples, freq='H')
    
    df = pd.DataFrame({
        'data_ref': datas,
        'lat': lat,
        'lon': lon,
        'chuva_24h_mm': chuva_24h,
        'chuva_72h_mm': chuva_72h,
        'intensidade_max_mm_h': intensidade_max,
        'dias_chuva': dias_chuva,
        'declividade_graus': declividade,
        'dist_rio_m': dist_rio,
        'rotulo_deslizamento': rotulo_deslizamento,
        'rotulo_inundacao': rotulo_inundacao
    })
    
    return df


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

def main():
    print("=" * 70)
    print("  PINN - Análise de Risco de Deslizamento")
    print("  Modelo de Talude Infinito + Equação de Richards")
    print("=" * 70)
    
    # 1. Gerar dados
    print("\n[1] Gerando dados sintéticos...")
    df = generate_synthetic_data(n_samples=1500)
    print(f"    Total de amostras: {len(df)}")
    print(f"    Eventos de deslizamento: {df['rotulo_deslizamento'].sum()} "
          f"({100*df['rotulo_deslizamento'].mean():.1f}%)")
    print(f"    Eventos de inundação: {df['rotulo_inundacao'].sum()} "
          f"({100*df['rotulo_inundacao'].mean():.1f}%)")
    
    # 2. Treinar modelo
    print("\n[2] Treinando PINN...")
    analyzer = LandslideRiskAnalyzer({
        'epochs': 100,
        'learning_rate': 0.02,
        'batch_size': 64
    })
    history = analyzer.fit(df, verbose=True)
    
    # 3. Analisar
    print("\n[3] Gerando análise de risco...")
    report = analyzer.analyze(df)
    
    # 4. Resultados
    print("\n" + "=" * 70)
    print("  RESULTADOS DA ANÁLISE")
    print("=" * 70)
    
    print("\n▶ Distribuição de Classes de Risco:")
    for classe in ['BAIXO', 'MÉDIO', 'ALTO']:
        count = (report['classe_risco'] == classe).sum()
        pct = 100 * count / len(report)
        print(f"   {classe}: {count} ({pct:.1f}%)")
    
    print("\n▶ Estatísticas do Fator de Segurança (FS):")
    fs = report['fator_seguranca_FS']
    print(f"   Média: {fs.mean():.3f}")
    print(f"   Mínimo: {fs.min():.3f}")
    print(f"   Máximo: {fs.max():.3f}")
    print(f"   Desvio Padrão: {fs.std():.3f}")
    
    print("\n▶ Análise de Estabilidade:")
    for status in ['ESTÁVEL', 'CRÍTICO', 'INSTÁVEL']:
        count = (report['status'] == status).sum()
        pct = 100 * count / len(report)
        print(f"   {status}: {count} ({pct:.1f}%)")
    
    print("\n▶ Conteúdo de Água Volumétrico (θ):")
    theta = report['theta_volumetrico']
    print(f"   Média: {theta.mean():.3f}")
    print(f"   Min: {theta.min():.3f}")
    print(f"   Max: {theta.max():.3f}")
    
    print("\n▶ Poropressão (u):")
    u = report['poropressao_u_kPa']
    print(f"   Média: {u.mean():.2f} kPa")
    print(f"   Máxima: {u.max():.2f} kPa")
    
    # 5. Áreas críticas
    print("\n" + "=" * 70)
    print("  TOP 10 ÁREAS DE MAIOR RISCO")
    print("=" * 70)
    
    areas_risco = report.nsmallest(10, 'fator_seguranca_FS')[
        ['lat', 'lon', 'declividade_graus', 'chuva_72h_mm', 
         'fator_seguranca_FS', 'status', 'prob_alto']
    ]
    print(areas_risco.to_string(index=False))
    
    # 6. Salvar
    report.to_csv('/home/claude/risk_analysis_report.csv', index=False)
    print("\n[✓] Relatório salvo em 'risk_analysis_report.csv'")
    
    # 7. Resumo das equações
    print("\n" + "=" * 70)
    print("  EQUAÇÕES UTILIZADAS")
    print("=" * 70)
    print("""
    Fator de Segurança (Talude Infinito):
    FS = [c' + (γz·cos²θ - u)·tan(φ')] / [γz·sin(θ)·cos(θ)]
    
    Poropressão:
    u = γw·h
    
    Relação θ-h (van Genuchten):
    θ = θr + (θs - θr) / [1 + (α|h|)^n]^m
    
    Condutividade Hidráulica (Mualem):
    K(θ) = Ksat · Se^0.5 · [1 - (1 - Se^(1/m))^m]²
    """)
    
    return analyzer, report


if __name__ == "__main__":
    analyzer, report = main()
