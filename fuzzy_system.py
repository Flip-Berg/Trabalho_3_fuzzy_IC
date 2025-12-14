import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import sys


class FuzzyMembership:
    #Funções de pertinência

    @staticmethod
    def triangular(x, a, b, c):
        """
        Função de pertinência triangular
        a: ponto esquerdo (pertinência 0)
        b: pico (pertinência 1)
        c: ponto direito (pertinência 0)
        """
        if x <= a or x >= c:
            return 0.0
        elif a < x <= b:
            return (x - a) / (b - a)
        else:  # b < x < c
            return (c - x) / (c - b)

    @staticmethod
    def trapezoidal(x, a, b, c, d):
        """
        Função de pertinência trapezoidal
        a: início (pertinência 0)
        b: início do platô (pertinência 1)
        c: fim do platô (pertinência 1)
        d: fim (pertinência 0)
        """
        if x <= a or x >= d:
            return 0.0
        elif a < x < b:
            return (x - a) / (b - a)
        elif b <= x <= c:
            return 1.0
        else:  # c < x < d
            return (d - x) / (d - c)

    @staticmethod
    def gaussian(x, c, sigma):
        """
        Função de pertinência gaussiana
        c: centro (onde pertinência = 1)
        sigma: desvio padrão (dispersão)
        """
        return np.exp(-((x - c) ** 2) / (2 * sigma ** 2))


class FuzzySystem:

    def __init__(self):
        # Faixas de valores das variáveis
        self.temp_range = [800, 1200]
        self.pressure_range = [4, 12]
        self.flow_range = [0, 3]

        # Funções de pertinência para Temperatura
        self.temp_low = lambda t: FuzzyMembership.trapezoidal(
            t, 800, 800, 850, 900)
        self.temp_medium = lambda t: FuzzyMembership.triangular(
            t, 850, 950, 1050)
        self.temp_high = lambda t: FuzzyMembership.trapezoidal(
            t, 1000, 1050, 1200, 1200)

        # Funções de pertinência para Pressão
        self.pressure_low = lambda p: FuzzyMembership.gaussian(p, 4, 1)
        self.pressure_medium = lambda p: FuzzyMembership.gaussian(p, 8, 1.5)
        self.pressure_high = lambda p: FuzzyMembership.gaussian(p, 12, 1)

        # Funções de pertinência para Vazão
        self.flow_low = lambda f: FuzzyMembership.trapezoidal(
            f, 0.0, 0.0, 0.5, 0.8)
        self.flow_med_low = lambda f: FuzzyMembership.triangular(
            f, 0.5, 0.9, 1.3)
        self.flow_medium = lambda f: FuzzyMembership.triangular(
            f, 1.0, 1.5, 2.0)
        self.flow_med_high = lambda f: FuzzyMembership.triangular(
            f, 1.7, 2.2, 2.6)
        self.flow_high = lambda f: FuzzyMembership.trapezoidal(
            f, 2.3, 2.6, 3.0, 3.0)

    def fuzzify_temperature(self, temp):
        return {
            'low': self.temp_low(temp),
            'medium': self.temp_medium(temp),
            'high': self.temp_high(temp)
        }

    def fuzzify_pressure(self, pressure):
        return {
            'low': self.pressure_low(pressure),
            'medium': self.pressure_medium(pressure),
            'high': self.pressure_high(pressure)
        }

    def apply_rules(self, temp_fuzzy, pressure_fuzzy):
        # Retorna os graus de pertinência para cada termo linguístico de saída
        output_fuzzy = {
            'low': 0.0,
            'med_low': 0.0,
            'medium': 0.0,
            'med_high': 0.0,
            'high': 0.0
        }

        # Regras do especialista
        # Regra 1: Se (T é Baixa) E (P é Baixa) Então (V é Baixa)
        output_fuzzy['low'] = max(output_fuzzy['low'],
                                  min(temp_fuzzy['low'], pressure_fuzzy['low']))
        
        # Regra 2: Se (T é Baixa) E (P é Média) Então (V é Média Baixa)
        output_fuzzy['med_low'] = max(output_fuzzy['med_low'],
                                      min(temp_fuzzy['low'], pressure_fuzzy['medium']))

        # Regra 3: Se (T é Baixa) E (P é Alta) Então (V é Média)
        output_fuzzy['medium'] = max(output_fuzzy['medium'],
                                     min(temp_fuzzy['low'], pressure_fuzzy['high']))

        # Regra 4: Se (T é Média) E (P é Baixa) Então (V é Média Baixa)
        output_fuzzy['med_low'] = max(output_fuzzy['med_low'],
                                      min(temp_fuzzy['medium'], pressure_fuzzy['low']))

        # Regra 5: Se (T é Média) E (P é Média) Então (V é Média)
        output_fuzzy['medium'] = max(output_fuzzy['medium'],
                                     min(temp_fuzzy['medium'], pressure_fuzzy['medium']))

        # Regra 6: Se (T é Média) E (P é Alta) Então (V é Média Alta)
        output_fuzzy['med_high'] = max(output_fuzzy['med_high'],
                                       min(temp_fuzzy['medium'], pressure_fuzzy['high']))

        # Regra 7: Se (T é Alta) E (P é Baixa) Então (V é Média)
        output_fuzzy['medium'] = max(output_fuzzy['medium'],
                                     min(temp_fuzzy['high'], pressure_fuzzy['low']))

        # Regra 8: Se (T é Alta) E (P é Média) Então (V é Média Alta)
        output_fuzzy['med_high'] = max(output_fuzzy['med_high'],
                                       min(temp_fuzzy['high'], pressure_fuzzy['medium']))

        # Regra 9: Se (T é Alta) E (P é Alta) Então (V é Alta)
        output_fuzzy['high'] = max(output_fuzzy['high'],
                                   min(temp_fuzzy['high'], pressure_fuzzy['high']))

        return output_fuzzy

    def defuzzify(self, output_fuzzy):
        # método do Centro de Massa (CoM)
        
        # Pontos de amostragem para cada termo linguístico de saída
        samples = np.linspace(self.flow_range[0], self.flow_range[1], 1000)

        # numerador e denominador para CoM
        numerator = 0.0
        denominator = 0.0

        for sample in samples:
            # pertinência do ponto para cada termo linguístico
            mem_low = self.flow_low(sample) * output_fuzzy['low']
            mem_med_low = self.flow_med_low(sample) * output_fuzzy['med_low']
            mem_medium = self.flow_medium(sample) * output_fuzzy['medium']
            mem_med_high = self.flow_med_high(
                sample) * output_fuzzy['med_high']
            mem_high = self.flow_high(sample) * output_fuzzy['high']

            # Pertinência máxima 
            mem_max = max(mem_low, mem_med_low, mem_medium,
                          mem_med_high, mem_high)

            numerator += sample * mem_max
            denominator += mem_max

        # Evita divisão por zero
        if denominator == 0:
            return np.mean(self.flow_range)

        return numerator / denominator

    def predict(self, temperature, pressure):
        #Prediz a vazão ideal para determinadas temperatura e pressão
        
        # Fuzzificação
        temp_fuzzy = self.fuzzify_temperature(temperature)
        pressure_fuzzy = self.fuzzify_pressure(pressure)

        # regras
        output_fuzzy = self.apply_rules(temp_fuzzy, pressure_fuzzy)

        # Desfuzzificação
        flow = self.defuzzify(output_fuzzy)

        # Garante que o resultado está dentro da faixa válida
        flow = np.clip(flow, self.flow_range[0], self.flow_range[1])

        return flow, output_fuzzy, temp_fuzzy, pressure_fuzzy

