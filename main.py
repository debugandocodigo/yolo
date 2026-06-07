from ultralytics import YOLO
import cv2

# 1. Carrega o modelo de IA (versão nano, bem leve)
modelo = YOLO("yolov8n.pt")

# 2. Roda a IA na sua foto
resultados = modelo("transito.jpg")

# 3. Salva a imagem com as caixas desenhadas
resultados[0].save(filename="resultado.jpg")

# Pega a imagem que a IA desenhou (em formato numpy/BGR)
imagem_plotada = resultados[0].plot()

# O FIX: Converte de BGR para RGB
imagem_correta = cv2.cvtColor(imagem_plotada, cv2.COLOR_BGR2RGB)

# Agora sim! Pode exibir ou salvar com as cores reais
cv2.imwrite("resultado_perfeito.jpg", cv2.cvtColor(imagem_correta, cv2.COLOR_RGB2BGR))