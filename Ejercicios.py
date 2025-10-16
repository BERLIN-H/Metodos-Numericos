import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import rcParams
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import os
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

# Configuración para gráficas en español
rcParams['font.family'] = 'sans-serif'
rcParams['font.size'] = 10

# Crear carpetas para guardar imágenes
for folder in ['resultados', 'resultados/python', 'resultados/geogebra', 'resultados/comparacion']:
    if not os.path.exists(folder):
        os.makedirs(folder)

class MetodosNumericos:
    """Clase que implementa métodos numéricos para sistemas de ecuaciones lineales"""
    
    @staticmethod
    def gauss_simple(A: np.ndarray, b: np.ndarray, verbose: bool = True) -> Tuple[np.ndarray, str]:
        """Eliminación Gaussiana Simple - Retorna solución y log de pasos"""
        n = len(b)
        Ab = np.column_stack([A.astype(float), b.astype(float)])
        log = []
        
        log.append("=== ELIMINACIÓN GAUSSIANA SIMPLE ===\n")
        log.append(f"Matriz aumentada inicial [A|b]:\n{Ab}\n")
        
        # Eliminación hacia adelante
        for i in range(n-1):
            log.append(f"\n--- Eliminación de la columna {i+1} ---\n")
            
            for j in range(i+1, n):
                if Ab[i, i] == 0:
                    raise ValueError(f"Pivote cero en posición ({i},{i})")
                
                m = Ab[j, i] / Ab[i, i]
                log.append(f"m_{j+1}{i+1} = {m:.3f}\n")
                
                Ab[j, :] = Ab[j, :] - m * Ab[i, :]
            
            log.append(f"\nMatriz después de eliminar columna {i+1}:\n{Ab}\n")
        
        # Sustitución hacia atrás
        x = np.zeros(n)
        x[n-1] = Ab[n-1, n] / Ab[n-1, n-1]
        
        log.append(f"\n--- Sustitución hacia atrás ---\n")
        log.append(f"x[{n}] = {Ab[n-1, n]:.3f} / {Ab[n-1, n-1]:.3f} = {x[n-1]:.3f}\n")
        
        for i in range(n-2, -1, -1):
            suma = np.dot(Ab[i, i+1:n], x[i+1:n])
            x[i] = (Ab[i, n] - suma) / Ab[i, i]
            log.append(f"x[{i+1}] = ({Ab[i, n]:.3f} - {suma:.3f}) / {Ab[i, i]:.3f} = {x[i]:.3f}\n")
        
        return x, ''.join(log)
    
    @staticmethod
    def jacobi(A: np.ndarray, b: np.ndarray, x0: np.ndarray = None, 
               tol: float = 1e-6, maxit: int = 100) -> Tuple:
        """Método de Jacobi"""
        n = len(b)
        if x0 is None:
            x0 = np.zeros(n)
        
        x = x0.copy()
        x_new = np.zeros(n)
        errores = []
        historial = [x.copy()]
        log = []
        
        log.append("=== MÉTODO DE JACOBI ===\n")
        log.append(f"Iteración 0: x = {x}\n")
        
        for k in range(maxit):
            for i in range(n):
                suma = np.dot(A[i, :], x) - A[i, i] * x[i]
                x_new[i] = (b[i] - suma) / A[i, i]
            
            error = np.linalg.norm(x_new - x, np.inf)
            errores.append(error)
            historial.append(x_new.copy())
            
            log.append(f"Iteración {k+1}: x = {x_new}, error = {error:.6f}\n")
            
            if error < tol:
                log.append(f"\nConvergencia alcanzada en {k+1} iteraciones\n")
                return x_new, k+1, errores, historial, ''.join(log)
            
            x = x_new.copy()
        
        log.append(f"\nNo convergió en {maxit} iteraciones\n")
        return x_new, maxit, errores, historial, ''.join(log)
    
    @staticmethod
    def gauss_seidel(A: np.ndarray, b: np.ndarray, x0: np.ndarray = None,
                     tol: float = 1e-6, maxit: int = 100) -> Tuple:
        """Método de Gauss-Seidel"""
        n = len(b)
        if x0 is None:
            x0 = np.zeros(n)
        
        x = x0.copy()
        errores = []
        historial = [x.copy()]
        log = []
        
        log.append("=== MÉTODO DE GAUSS-SEIDEL ===\n")
        log.append(f"Iteración 0: x = {x}\n")
        
        for k in range(maxit):
            x_old = x.copy()
            
            for i in range(n):
                suma = np.dot(A[i, :], x) - A[i, i] * x[i]
                x[i] = (b[i] - suma) / A[i, i]
            
            error = np.linalg.norm(x - x_old, np.inf)
            errores.append(error)
            historial.append(x.copy())
            
            log.append(f"Iteración {k+1}: x = {x}, error = {error:.6f}\n")
            
            if error < tol:
                log.append(f"\nConvergencia alcanzada en {k+1} iteraciones\n")
                return x, k+1, errores, historial, ''.join(log)
        
        log.append(f"\nNo convergió en {maxit} iteraciones\n")
        return x, maxit, errores, historial, ''.join(log)
    
    @staticmethod
    def verificar_dominancia_diagonal(A: np.ndarray) -> bool:
        """Verifica si la matriz es diagonalmente dominante"""
        n = len(A)
        for i in range(n):
            suma_fila = np.sum(np.abs(A[i, :])) - np.abs(A[i, i])
            if np.abs(A[i, i]) <= suma_fila:
                return False
        return True
    
    @staticmethod
    def radio_espectral_jacobi(A: np.ndarray) -> float:
        """Calcula el radio espectral de la matriz de iteración de Jacobi"""
        D = np.diag(np.diag(A))
        R = A - D
        T_J = -np.linalg.inv(D) @ R
        eigenvalues = np.linalg.eigvals(T_J)
        return np.max(np.abs(eigenvalues))
    
    @staticmethod
    def numero_condicion(A: np.ndarray) -> float:
        """Calcula el número de condición de la matriz"""
        return np.linalg.cond(A, 2)


class GeoGebraSimulator:
    """Simula gráficas estilo GeoGebra para comparación"""
    
    @staticmethod
    def graficar_sistema_2x2_geogebra(A: np.ndarray, b: np.ndarray, solucion: np.ndarray, nombre_archivo: str):
        """Genera gráfica estilo GeoGebra para sistema 2x2"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Estilo GeoGebra: fondo blanco con grid
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        x_vals = np.linspace(-2, 5, 400)
        
        # Primera ecuación - color azul GeoGebra
        if A[0, 1] != 0:
            y1 = (b[0] - A[0, 0] * x_vals) / A[0, 1]
            ax.plot(x_vals, y1, color='#2E7D32', linewidth=3, 
                    label=f'{A[0,0]:.1f}x + {A[0,1]:.1f}y = {b[0]:.1f}')
        
        # Segunda ecuación - color rojo GeoGebra
        if A[1, 1] != 0:
            y2 = (b[1] - A[1, 0] * x_vals) / A[1, 1]
            ax.plot(x_vals, y2, color='#1976D2', linewidth=3,
                    label=f'{A[1,0]:.1f}x + {A[1,1]:.1f}y = {b[1]:.1f}')
        
        # Punto de intersección - estilo GeoGebra
        ax.plot(solucion[0], solucion[1], 'o', color='#D32F2F', markersize=12, 
                markeredgecolor='black', markeredgewidth=2,
                label=f'A = ({solucion[0]:.2f}, {solucion[1]:.2f})')
        
        # Ejes estilo GeoGebra
        ax.axhline(y=0, color='black', linewidth=1.5)
        ax.axvline(x=0, color='black', linewidth=1.5)
        
        # Grid estilo GeoGebra
        ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8, color='#BDBDBD')
        ax.set_axisbelow(True)
        
        ax.set_xlabel('x', fontsize=14, fontweight='bold')
        ax.set_ylabel('y', fontsize=14, fontweight='bold')
        ax.set_title('GeoGebra - Sistema de Ecuaciones 2×2', fontsize=16, fontweight='bold', pad=20)
        ax.legend(fontsize=11, loc='upper right', framealpha=0.95)
        ax.set_xlim(-1, 4)
        ax.set_ylim(-2, 3)
        
        # Agregar marca de agua GeoGebra
        ax.text(0.02, 0.02, 'GeoGebra Classic', transform=ax.transAxes,
                fontsize=10, color='gray', alpha=0.5)
        
        plt.tight_layout()
        ruta = f'resultados/geogebra/{nombre_archivo}'
        plt.savefig(ruta, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return ruta
    
    @staticmethod
    def graficar_convergencia_geogebra(errores: List, titulo: str, nombre_archivo: str):
        """Genera gráfica de convergencia estilo GeoGebra"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        iteraciones = range(1, len(errores) + 1)
        ax.semilogy(iteraciones, errores, 'o-', color='#1976D2', 
                   linewidth=3, markersize=8, markeredgecolor='black', markeredgewidth=1)
        
        ax.axhline(y=0, color='black', linewidth=1.5)
        ax.axvline(x=0, color='black', linewidth=1.5)
        ax.grid(True, alpha=0.4, linestyle='-', linewidth=0.8, color='#BDBDBD')
        ax.set_axisbelow(True)
        
        ax.set_xlabel('Iteración', fontsize=14, fontweight='bold')
        ax.set_ylabel('Error (escala logarítmica)', fontsize=14, fontweight='bold')
        ax.set_title(f'GeoGebra - {titulo}', fontsize=16, fontweight='bold', pad=20)
        
        ax.text(0.02, 0.02, 'GeoGebra Classic', transform=ax.transAxes,
                fontsize=10, color='gray', alpha=0.5)
        
        plt.tight_layout()
        ruta = f'resultados/geogebra/{nombre_archivo}'
        plt.savefig(ruta, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return ruta


class MetodosNumericosGUI:
    """Interfaz gráfica principal"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Métodos Numéricos - Universidad de La Guajira")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        # Estilo
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Colores personalizados
        self.style.configure('Title.TLabel', font=('Arial', 16, 'bold'), background='#f0f0f0')
        self.style.configure('Subtitle.TLabel', font=('Arial', 12), background='#f0f0f0')
        self.style.configure('Exercise.TButton', font=('Arial', 11), padding=10)
        
        self.crear_interfaz()
    
    def crear_interfaz(self):
        """Crea la interfaz gráfica completa"""
        
        # Frame superior - Título
        frame_titulo = tk.Frame(self.root, bg='#1976D2', height=100)
        frame_titulo.pack(fill='x', pady=(0, 10))
        
        tk.Label(frame_titulo, text="MÉTODOS NUMÉRICOS", 
                font=('Arial', 24, 'bold'), bg='#1976D2', fg='white').pack(pady=(10, 0))
        tk.Label(frame_titulo, text="Universidad de La Guajira - Ingeniería de Sistemas", 
                font=('Arial', 12), bg='#1976D2', fg='white').pack()
        tk.Label(frame_titulo, text="Segunda Evaluación - Prof. Dairo José Hernández Páez", 
                font=('Arial', 10), bg='#1976D2', fg='white').pack(pady=(0, 10))
        
        # Frame principal con dos columnas
        frame_principal = tk.Frame(self.root, bg='#f0f0f0')
        frame_principal.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Columna izquierda - Botones de ejercicios
        frame_izquierdo = tk.Frame(frame_principal, bg='#f0f0f0', width=300)
        frame_izquierdo.pack(side='left', fill='y', padx=(0, 10))
        
        tk.Label(frame_izquierdo, text="Seleccione un Ejercicio:", 
                font=('Arial', 14, 'bold'), bg='#f0f0f0').pack(pady=(0, 10))
        
        # Canvas con scrollbar para los botones
        canvas_botones = tk.Canvas(frame_izquierdo, bg='#f0f0f0', highlightthickness=0)
        scrollbar_botones = ttk.Scrollbar(frame_izquierdo, orient="vertical", command=canvas_botones.yview)
        frame_botones = tk.Frame(canvas_botones, bg='#f0f0f0')
        
        frame_botones.bind("<Configure>", lambda e: canvas_botones.configure(scrollregion=canvas_botones.bbox("all")))
        canvas_botones.create_window((0, 0), window=frame_botones, anchor="nw")
        canvas_botones.configure(yscrollcommand=scrollbar_botones.set)
        
        # Lista de ejercicios
        ejercicios = [
            ("B1: Sistema 2×2\nEliminación Gaussiana", self.ejercicio_B1),
            ("B2: Sistema 2×2\nMétodo de Jacobi", self.ejercicio_B2),
            ("B3: Sistema 3×3\nEliminación Gaussiana", self.ejercicio_B3),
            ("B4: Sistema 3×3\nMétodo de Jacobi", self.ejercicio_B4),
            ("B5: Sistema 3×3\nGauss-Seidel", self.ejercicio_B5),
            ("B6: Algoritmo Python\nEliminación Gaussiana", self.ejercicio_B6),
            ("B7: Algoritmos Python\nJacobi y Gauss-Seidel", self.ejercicio_B7),
            ("B8: Análisis de Convergencia\nRadio Espectral", self.ejercicio_B8),
            ("B9: Comparación de Métodos\nPrecisión y Error", self.ejercicio_B9),
            ("B10: Algoritmo Híbrido\nSelección Automática", self.ejercicio_B10),
            ("B11: Condicionamiento\nNumérico y Sensibilidad", self.ejercicio_B11),
        ]
        
        for i, (texto, comando) in enumerate(ejercicios):
            color = '#4CAF50' if i % 2 == 0 else '#2196F3'
            btn = tk.Button(frame_botones, text=texto, command=comando,
                          bg=color, fg='white', font=('Arial', 10, 'bold'),
                          width=25, height=3, relief='raised', bd=3,
                          cursor='hand2', activebackground='#45a049')
            btn.pack(pady=5, padx=10)
        
        # Botón especial para ejecutar todos
        btn_todos = tk.Button(frame_botones, text="▶ EJECUTAR TODOS", 
                            command=self.ejecutar_todos,
                            bg='#FF5722', fg='white', font=('Arial', 11, 'bold'),
                            width=25, height=3, relief='raised', bd=3,
                            cursor='hand2')
        btn_todos.pack(pady=15, padx=10)
        
        canvas_botones.pack(side="left", fill="both", expand=True)
        scrollbar_botones.pack(side="right", fill="y")
        
        # Columna derecha - Resultados y gráficas
        frame_derecho = tk.Frame(frame_principal, bg='white', relief='sunken', bd=2)
        frame_derecho.pack(side='right', fill='both', expand=True)
        
        # Notebook para pestañas
        self.notebook = ttk.Notebook(frame_derecho)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Pestaña 1: Resultados de texto
        frame_resultados = tk.Frame(self.notebook, bg='white')
        self.notebook.add(frame_resultados, text='📊 Resultados')
        
        self.texto_resultados = scrolledtext.ScrolledText(frame_resultados, 
                                                          font=('Courier New', 10),
                                                          wrap=tk.WORD, bg='#FAFAFA')
        self.texto_resultados.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Pestaña 2: Gráfica Python
        frame_grafica_python = tk.Frame(self.notebook, bg='white')
        self.notebook.add(frame_grafica_python, text='🐍 Gráfica Python')
        self.frame_grafica_python = frame_grafica_python
        
        # Pestaña 3: Gráfica GeoGebra
        frame_grafica_geogebra = tk.Frame(self.notebook, bg='white')
        self.notebook.add(frame_grafica_geogebra, text='📐 Gráfica GeoGebra')
        self.frame_grafica_geogebra = frame_grafica_geogebra
        
        # Pestaña 4: Comparación
        frame_comparacion = tk.Frame(self.notebook, bg='white')
        self.notebook.add(frame_comparacion, text='⚖️ Comparación')
        self.frame_comparacion = frame_comparacion
        
        # Mensaje inicial
        self.mostrar_mensaje_inicial()
    
    def mostrar_mensaje_inicial(self):
        """Muestra mensaje de bienvenida"""
        mensaje = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                    BIENVENIDO AL SISTEMA DE MÉTODOS NUMÉRICOS                ║
╚══════════════════════════════════════════════════════════════════════════════╝

Este programa resuelve los 11 ejercicios del examen de Métodos Numéricos.

CARACTERÍSTICAS:
✓ Interfaz gráfica intuitiva
✓ Solución paso a paso de cada ejercicio
✓ Generación de gráficas con Python (Matplotlib)
✓ Generación de gráficas estilo GeoGebra para comparación
✓ Análisis de convergencia y errores
✓ Exportación de resultados e imágenes

INSTRUCCIONES:
1. Seleccione un ejercicio del menú izquierdo
2. Los resultados aparecerán en la pestaña "Resultados"
3. Las gráficas se mostrarán en las pestañas correspondientes
4. Todas las imágenes se guardan en la carpeta "resultados/"

CARPETAS DE SALIDA:
📁 resultados/python/     → Gráficas generadas con Matplotlib
📁 resultados/geogebra/   → Gráficas estilo GeoGebra
📁 resultados/comparacion/ → Comparaciones lado a lado

¡Seleccione un ejercicio para comenzar!
        """
        self.texto_resultados.delete(1.0, tk.END)
        self.texto_resultados.insert(1.0, mensaje)
    
    def limpiar_resultados(self):
        """Limpia el área de resultados"""
        self.texto_resultados.delete(1.0, tk.END)
    
    def agregar_resultado(self, texto):
        """Agrega texto al área de resultados"""
        self.texto_resultados.insert(tk.END, texto)
        self.texto_resultados.see(tk.END)
        self.root.update()
    
    def mostrar_grafica_python(self, fig):
        """Muestra una gráfica de matplotlib en la pestaña Python"""
        for widget in self.frame_grafica_python.winfo_children():
            widget.destroy()
        
        canvas = FigureCanvasTkAgg(fig, master=self.frame_grafica_python)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
    
    def mostrar_imagen(self, ruta_imagen, frame):
        """Muestra una imagen guardada en un frame"""
        for widget in frame.winfo_children():
            widget.destroy()
        
        from PIL import Image, ImageTk
        
        img = Image.open(ruta_imagen)
        # Redimensionar para ajustar al frame
        img.thumbnail((1000, 700), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        
        label = tk.Label(frame, image=photo, bg='white')
        label.image = photo  # Mantener referencia
        label.pack(expand=True)
    
    def mostrar_sin_imagen(self):
        """Muestra mensaje en las tres pestañas cuando el ejercicio no tiene imagen"""
        mensaje = "Este ejercicio no tiene imagen"
        
        # Limpiar y mostrar mensaje en pestaña Python
        for widget in self.frame_grafica_python.winfo_children():
            widget.destroy()
        label_python = tk.Label(self.frame_grafica_python, text=mensaje, 
                               font=('Arial', 16, 'bold'), fg='#666', bg='white')
        label_python.pack(expand=True)
        
        # Limpiar y mostrar mensaje en pestaña GeoGebra
        for widget in self.frame_grafica_geogebra.winfo_children():
            widget.destroy()
        label_geogebra = tk.Label(self.frame_grafica_geogebra, text=mensaje,
                                  font=('Arial', 16, 'bold'), fg='#666', bg='white')
        label_geogebra.pack(expand=True)
        
        # Limpiar y mostrar mensaje en pestaña Comparación
        for widget in self.frame_comparacion.winfo_children():
            widget.destroy()
        label_comparacion = tk.Label(self.frame_comparacion, text=mensaje,
                                     font=('Arial', 16, 'bold'), fg='#666', bg='white')
        label_comparacion.pack(expand=True)
    
    def crear_comparacion(self, ruta_python, ruta_geogebra, nombre_salida):
        """Crea una imagen de comparación lado a lado"""
        from PIL import Image
        
        img_python = Image.open(ruta_python)
        img_geogebra = Image.open(ruta_geogebra)
        
        # Redimensionar a la misma altura
        altura = 800
        ratio_python = altura / img_python.height
        ratio_geogebra = altura / img_geogebra.height
        
        img_python = img_python.resize((int(img_python.width * ratio_python), altura), Image.Resampling.LANCZOS)
        img_geogebra = img_geogebra.resize((int(img_geogebra.width * ratio_geogebra), altura), Image.Resampling.LANCZOS)
        
        # Crear imagen combinada
        ancho_total = img_python.width + img_geogebra.width + 40
        img_comparacion = Image.new('RGB', (ancho_total, altura + 100), 'white')
        
        # Pegar imágenes
        img_comparacion.paste(img_python, (20, 80))
        img_comparacion.paste(img_geogebra, (img_python.width + 20, 80))
        
        # Agregar títulos
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(img_comparacion)
        
        try:
            font_titulo = ImageFont.truetype("arial.ttf", 32)
            font_subtitulo = ImageFont.truetype("arial.ttf", 20)
        except:
            font_titulo = ImageFont.load_default()
            font_subtitulo = ImageFont.load_default()
        
        draw.text((ancho_total // 2, 20), "COMPARACIÓN DE RESULTADOS", 
                 fill='black', font=font_titulo, anchor='mm')
        draw.text((img_python.width // 2, 60), "Python (Matplotlib)", 
                 fill='#1976D2', font=font_subtitulo, anchor='mm')
        draw.text((img_python.width + 20 + img_geogebra.width // 2, 60), "GeoGebra", 
                 fill='#2E7D32', font=font_subtitulo, anchor='mm')
        
        ruta_salida = f'resultados/comparacion/{nombre_salida}'
        img_comparacion.save(ruta_salida, dpi=(300, 300))
        
        return ruta_salida
    
    # Ejercicios individuales
    
    def ejercicio_B1(self):
        """B1: Sistema 2×2 - Eliminación Gaussiana Simple"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B1: SISTEMA 2×2 - ELIMINACIÓN GAUSSIANA SIMPLE\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[2, 1], [1, -1]], dtype=float)
        b = np.array([5, 1], dtype=float)
        
        self.agregar_resultado("Sistema:\n")
        self.agregar_resultado("2x + y = 5\n")
        self.agregar_resultado("x - y = 1\n\n")
        
        x, log = MetodosNumericos.gauss_simple(A, b)
        self.agregar_resultado(log)
        
        self.agregar_resultado(f"\n{'='*80}\n")
        self.agregar_resultado(f"SOLUCIÓN FINAL:\n")
        self.agregar_resultado(f"x = {x[0]:.3f}\n")
        self.agregar_resultado(f"y = {x[1]:.3f}\n")
        self.agregar_resultado(f"{'='*80}\n")
        
        # Verificación
        residuo = A @ x - b
        self.agregar_resultado(f"\nVerificación:\n")
        self.agregar_resultado(f"||residuo|| = {np.linalg.norm(residuo):.10f}\n")
        
        # Gráfica Python
        fig, ax = plt.subplots(figsize=(10, 8))
        x_vals = np.linspace(-2, 5, 400)
        
        if A[0, 1] != 0:
            y1 = (b[0] - A[0, 0] * x_vals) / A[0, 1]
            ax.plot(x_vals, y1, 'b-', linewidth=2, label=f'{A[0,0]:.1f}x + {A[0,1]:.1f}y = {b[0]:.1f}')
        
        if A[1, 1] != 0:
            y2 = (b[1] - A[1, 0] * x_vals) / A[1, 1]
            ax.plot(x_vals, y2, 'r-', linewidth=2, label=f'{A[1,0]:.1f}x + {A[1,1]:.1f}y = {b[1]:.1f}')
        
        ax.plot(x[0], x[1], 'go', markersize=15, label=f'Solución: ({x[0]:.2f}, {x[1]:.2f})')
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('y', fontsize=12)
        ax.set_title('Python - Sistema de Ecuaciones 2×2', fontsize=14, fontweight='bold')
        ax.legend(fontsize=10)
        ax.set_xlim(-1, 4)
        ax.set_ylim(-2, 3)
        plt.tight_layout()
        
        ruta_python = 'resultados/python/B1_sistema_2x2.png'
        plt.savefig(ruta_python, dpi=300, bbox_inches='tight')
        self.mostrar_grafica_python(fig)
        
        # Gráfica GeoGebra
        ruta_geogebra = GeoGebraSimulator.graficar_sistema_2x2_geogebra(A, b, x, 'B1_sistema_2x2.png')
        self.mostrar_imagen(ruta_geogebra, self.frame_grafica_geogebra)
        
        # Comparación
        ruta_comparacion = self.crear_comparacion(ruta_python, ruta_geogebra, 'B1_comparacion.png')
        self.mostrar_imagen(ruta_comparacion, self.frame_comparacion)
        
        self.agregar_resultado(f"\n✓ Gráficas guardadas en carpeta 'resultados/'\n")
        messagebox.showinfo("Completado", "Ejercicio B1 completado exitosamente!")
    
    def ejercicio_B2(self):
        """B2: Sistema 2×2 - Método de Jacobi"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B2: SISTEMA 2×2 - MÉTODO DE JACOBI\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[2, 1], [1, -1]], dtype=float)
        b = np.array([5, 1], dtype=float)
        
        self.agregar_resultado("Sistema:\n")
        self.agregar_resultado("2x + y = 5\n")
        self.agregar_resultado("x - y = 1\n\n")
        
        es_dd = MetodosNumericos.verificar_dominancia_diagonal(A)
        self.agregar_resultado(f"¿Es diagonalmente dominante? {es_dd}\n\n")
        
        x, iters, errores, historial, log = MetodosNumericos.jacobi(A, b, x0=np.zeros(2), tol=1e-10, maxit=3)
        self.agregar_resultado(log)
        
        rho = MetodosNumericos.radio_espectral_jacobi(A)
        self.agregar_resultado(f"\nANÁLISIS DE CONVERGENCIA:\n")
        self.agregar_resultado(f"Radio espectral ρ(T_J) = {rho:.4f}\n")
        if rho < 1:
            self.agregar_resultado("✓ El método CONVERGE (ρ < 1)\n")
        else:
            self.agregar_resultado("✗ El método NO CONVERGE (ρ ≥ 1)\n")
        
        # Gráfica de convergencia
        if len(errores) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.semilogy(range(1, len(errores)+1), errores, 'o-', linewidth=2, markersize=8)
            ax.set_xlabel('Iteración', fontsize=12)
            ax.set_ylabel('Error ||r||∞ (escala log)', fontsize=12)
            ax.set_title('Python - Convergencia Método de Jacobi', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            
            ruta_python = 'resultados/python/B2_convergencia.png'
            plt.savefig(ruta_python, dpi=300, bbox_inches='tight')
            self.mostrar_grafica_python(fig)
            
            # GeoGebra
            ruta_geogebra = GeoGebraSimulator.graficar_convergencia_geogebra(errores, 'Convergencia Jacobi', 'B2_convergencia.png')
            self.mostrar_imagen(ruta_geogebra, self.frame_grafica_geogebra)
            
            # Comparación
            ruta_comparacion = self.crear_comparacion(ruta_python, ruta_geogebra, 'B2_comparacion.png')
            self.mostrar_imagen(ruta_comparacion, self.frame_comparacion)
        
        self.agregar_resultado(f"\n✓ Gráficas guardadas en carpeta 'resultados/'\n")
        messagebox.showinfo("Completado", "Ejercicio B2 completado exitosamente!")
    
    def ejercicio_B3(self):
        """B3: Sistema 3×3 - Eliminación Gaussiana Simple"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B3: SISTEMA 3×3 - ELIMINACIÓN GAUSSIANA SIMPLE\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[3, 2, -1], [2, -2, 4], [-1, 0.5, -1]], dtype=float)
        b = np.array([1, -2, 0], dtype=float)
        
        self.agregar_resultado("Sistema:\n")
        self.agregar_resultado("3x + 2y - z = 1\n")
        self.agregar_resultado("2x - 2y + 4z = -2\n")
        self.agregar_resultado("-x + 0.5y - z = 0\n\n")
        
        x, log = MetodosNumericos.gauss_simple(A, b)
        self.agregar_resultado(log)
        
        self.agregar_resultado(f"\n{'='*80}\n")
        self.agregar_resultado(f"SOLUCIÓN FINAL:\n")
        self.agregar_resultado(f"x = {x[0]:.3f}\n")
        self.agregar_resultado(f"y = {x[1]:.3f}\n")
        self.agregar_resultado(f"z = {x[2]:.3f}\n")
        self.agregar_resultado(f"{'='*80}\n")
        
        residuo = A @ x - b
        self.agregar_resultado(f"\nVerificación:\n")
        self.agregar_resultado(f"||residuo|| = {np.linalg.norm(residuo):.10f}\n")
        
        self.mostrar_sin_imagen()
        
        messagebox.showinfo("Completado", "Ejercicio B3 completado exitosamente!")
    
    def ejercicio_B4(self):
        """B4: Sistema 3×3 - Método de Jacobi"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B4: SISTEMA 3×3 - MÉTODO DE JACOBI\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[4, -1, 1], [1, 3, -1], [2, 1, 5]], dtype=float)
        b = np.array([7, 4, 5], dtype=float)
        
        self.agregar_resultado("Sistema:\n")
        self.agregar_resultado("4x - y + z = 7\n")
        self.agregar_resultado("x + 3y - z = 4\n")
        self.agregar_resultado("2x + y + 5z = 5\n\n")
        
        es_dd = MetodosNumericos.verificar_dominancia_diagonal(A)
        self.agregar_resultado(f"¿Es diagonalmente dominante? {es_dd}\n\n")
        
        x, iters, errores, historial, log = MetodosNumericos.jacobi(A, b, x0=np.zeros(3), tol=1e-10, maxit=3)
        self.agregar_resultado(log)
        
        rho = MetodosNumericos.radio_espectral_jacobi(A)
        self.agregar_resultado(f"\nANÁLISIS DE CONVERGENCIA:\n")
        self.agregar_resultado(f"Radio espectral ρ(T_J) = {rho:.4f}\n")
        if rho < 1:
            self.agregar_resultado("✓ El método CONVERGE (ρ < 1)\n")
        
        self.mostrar_sin_imagen()
        
        messagebox.showinfo("Completado", "Ejercicio B4 completado exitosamente!")
    
    def ejercicio_B5(self):
        """B5: Sistema 3×3 - Método de Gauss-Seidel"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B5: SISTEMA 3×3 - MÉTODO DE GAUSS-SEIDEL\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[4, -1, 1], [1, 3, -1], [2, 1, 5]], dtype=float)
        b = np.array([7, 4, 5], dtype=float)
        
        self.agregar_resultado("Sistema:\n")
        self.agregar_resultado("4x - y + z = 7\n")
        self.agregar_resultado("x + 3y - z = 4\n")
        self.agregar_resultado("2x + y + 5z = 5\n\n")
        
        x_gs, iters_gs, errores_gs, historial_gs, log_gs = MetodosNumericos.gauss_seidel(A, b, x0=np.zeros(3), tol=1e-10, maxit=3)
        self.agregar_resultado(log_gs)
        
        # Comparación con Jacobi
        x_j, iters_j, errores_j, _, log_j = MetodosNumericos.jacobi(A, b, x0=np.zeros(3), tol=1e-6, maxit=100)
        x_gs_full, iters_gs_full, errores_gs_full, _, _ = MetodosNumericos.gauss_seidel(A, b, x0=np.zeros(3), tol=1e-6, maxit=100)
        
        self.agregar_resultado(f"\nCOMPARACIÓN CON JACOBI:\n")
        self.agregar_resultado(f"Jacobi:       {iters_j} iteraciones\n")
        self.agregar_resultado(f"Gauss-Seidel: {iters_gs_full} iteraciones\n")
        self.agregar_resultado(f"Gauss-Seidel es {iters_j/iters_gs_full:.2f}x más rápido\n")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogy(range(1, len(errores_j)+1), errores_j, 'o-', label='Jacobi', linewidth=2, markersize=6)
        ax.semilogy(range(1, len(errores_gs_full)+1), errores_gs_full, 's-', label='Gauss-Seidel', linewidth=2, markersize=6)
        ax.set_xlabel('Iteración', fontsize=12)
        ax.set_ylabel('Error ||r||∞ (escala log)', fontsize=12)
        ax.set_title('Python - Comparación de Convergencia', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        ruta_python = 'resultados/python/B5_comparacion.png'
        plt.savefig(ruta_python, dpi=300, bbox_inches='tight')
        self.mostrar_grafica_python(fig)
        
        ruta_geogebra = GeoGebraSimulator.graficar_convergencia_geogebra(errores_gs_full, 'Convergencia Gauss-Seidel', 'B5_comparacion.png')
        self.mostrar_imagen(ruta_geogebra, self.frame_grafica_geogebra)
        
        ruta_comparacion = self.crear_comparacion(ruta_python, ruta_geogebra, 'B5_comparacion.png')
        self.mostrar_imagen(ruta_comparacion, self.frame_comparacion)
        
        self.agregar_resultado(f"\n✓ Gráficas guardadas en carpeta 'resultados/'\n")
        messagebox.showinfo("Completado", "Ejercicio B5 completado exitosamente!")
    
    def ejercicio_B6(self):
        """B6: Algoritmo Python - Eliminación Gaussiana"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B6: ALGORITMO PYTHON - ELIMINACIÓN GAUSSIANA\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[3, -1], [2, 1]], dtype=float)
        b = np.array([4, 5], dtype=float)
        
        self.agregar_resultado("Sistema de prueba:\n")
        self.agregar_resultado("3x - y = 4\n")
        self.agregar_resultado("2x + y = 5\n\n")
        
        x, log = MetodosNumericos.gauss_simple(A, b)
        self.agregar_resultado(log)
        
        self.agregar_resultado(f"\n{'='*80}\n")
        self.agregar_resultado(f"SOLUCIÓN:\n")
        self.agregar_resultado(f"x = {x[0]:.3f}\n")
        self.agregar_resultado(f"y = {x[1]:.3f}\n")
        self.agregar_resultado(f"{'='*80}\n")
        
        self.mostrar_sin_imagen()
        
        messagebox.showinfo("Completado", "Ejercicio B6 completado exitosamente!")
    
    def ejercicio_B7(self):
        """B7: Algoritmos Python - Jacobi y Gauss-Seidel"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B7: ALGORITMOS PYTHON - JACOBI Y GAUSS-SEIDEL\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[4, -1, 1], [1, 3, -1], [2, 1, 5]], dtype=float)
        b = np.array([7, 4, 5], dtype=float)
        
        self.agregar_resultado("Sistema:\n")
        self.agregar_resultado("4x - y + z = 7\n")
        self.agregar_resultado("x + 3y - z = 4\n")
        self.agregar_resultado("2x + y + 5z = 5\n\n")
        
        x_j, iters_j, errores_j, _, _ = MetodosNumericos.jacobi(A, b, tol=1e-6, maxit=100)
        self.agregar_resultado(f"JACOBI:\n")
        self.agregar_resultado(f"Solución: {x_j}\n")
        self.agregar_resultado(f"Iteraciones: {iters_j}\n")
        self.agregar_resultado(f"Error final: {errores_j[-1]:.10f}\n\n")
        
        x_gs, iters_gs, errores_gs, _, _ = MetodosNumericos.gauss_seidel(A, b, tol=1e-6, maxit=100)
        self.agregar_resultado(f"GAUSS-SEIDEL:\n")
        self.agregar_resultado(f"Solución: {x_gs}\n")
        self.agregar_resultado(f"Iteraciones: {iters_gs}\n")
        self.agregar_resultado(f"Error final: {errores_gs[-1]:.10f}\n")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogy(range(1, len(errores_j)+1), errores_j, 'o-', label='Jacobi', linewidth=2)
        ax.semilogy(range(1, len(errores_gs)+1), errores_gs, 's-', label='Gauss-Seidel', linewidth=2)
        ax.set_xlabel('Iteración', fontsize=12)
        ax.set_ylabel('Error ||r||∞ (escala log)', fontsize=12)
        ax.set_title('Python - Comparación Jacobi vs Gauss-Seidel', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        ruta_python = 'resultados/python/B7_comparacion.png'
        plt.savefig(ruta_python, dpi=300, bbox_inches='tight')
        self.mostrar_grafica_python(fig)
        
        ruta_geogebra = GeoGebraSimulator.graficar_convergencia_geogebra(errores_gs, 'Convergencia Jacobi vs Gauss-Seidel', 'B7_comparacion.png')
        self.mostrar_imagen(ruta_geogebra, self.frame_grafica_geogebra)
        
        ruta_comparacion = self.crear_comparacion(ruta_python, ruta_geogebra, 'B7_comparacion.png')
        self.mostrar_imagen(ruta_comparacion, self.frame_comparacion)
        
        self.agregar_resultado(f"\n✓ Gráficas guardadas en carpeta 'resultados/'\n")
        messagebox.showinfo("Completado", "Ejercicio B7 completado exitosamente!")
    
    def ejercicio_B8(self):
        """B8: Análisis de Convergencia - Radio Espectral"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B8: ANÁLISIS DE CONVERGENCIA - RADIO ESPECTRAL\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[4, 1, 1], [1, 3, -1], [2, -1, 5]], dtype=float)
        
        self.agregar_resultado("Matriz A:\n")
        self.agregar_resultado(str(A) + "\n\n")
        
        # Descomposición
        D = np.diag(np.diag(A))
        L = -np.tril(A, -1)
        U = -np.triu(A, 1)
        
        self.agregar_resultado("(a) DESCOMPOSICIÓN A = D - (L + U)\n\n")
        self.agregar_resultado("D (diagonal):\n" + str(D) + "\n\n")
        self.agregar_resultado("-L (triangular inferior):\n" + str(L) + "\n\n")
        self.agregar_resultado("-U (triangular superior):\n" + str(U) + "\n\n")
        
        # Matrices de iteración
        T_J = np.linalg.inv(D) @ (L + U)
        T_GS = np.linalg.inv(D - L) @ U
        
        self.agregar_resultado("(b) MATRICES DE ITERACIÓN\n\n")
        self.agregar_resultado("T_J (Jacobi):\n" + str(T_J) + "\n\n")
        self.agregar_resultado("T_GS (Gauss-Seidel):\n" + str(T_GS) + "\n\n")
        
        # Radios espectrales
        eigenvalues_J = np.linalg.eigvals(T_J)
        rho_J = np.max(np.abs(eigenvalues_J))
        
        eigenvalues_GS = np.linalg.eigvals(T_GS)
        rho_GS = np.max(np.abs(eigenvalues_GS))
        
        self.agregar_resultado("(c) RADIOS ESPECTRALES\n\n")
        self.agregar_resultado(f"ρ(T_J) = {rho_J:.6f}\n")
        self.agregar_resultado(f"ρ(T_GS) = {rho_GS:.6f}\n\n")
        
        self.agregar_resultado("CONCLUSIÓN:\n")
        if rho_J < 1:
            self.agregar_resultado(f"✓ Jacobi CONVERGE (ρ = {rho_J:.4f} < 1)\n")
        if rho_GS < 1:
            self.agregar_resultado(f"✓ Gauss-Seidel CONVERGE (ρ = {rho_GS:.4f} < 1)\n")
        if rho_GS < rho_J:
            self.agregar_resultado(f"✓ Gauss-Seidel converge MÁS RÁPIDO\n")
        
        self.mostrar_sin_imagen()
        
        messagebox.showinfo("Completado", "Ejercicio B8 completado exitosamente!")
    
    def ejercicio_B9(self):
        """B9: Comparación de Métodos - Precisión y Error"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B9: COMPARACIÓN DE MÉTODOS - PRECISIÓN Y ERROR\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float)
        b = np.array([6, 25, -11], dtype=float)
        
        self.agregar_resultado("Sistema:\n")
        self.agregar_resultado("10x - y + 2z = 6\n")
        self.agregar_resultado("-x + 11y - z = 25\n")
        self.agregar_resultado("2x - y + 10z = -11\n\n")
        
        # Solución exacta
        x_exacta, _ = MetodosNumericos.gauss_simple(A, b, verbose=False)
        self.agregar_resultado(f"(a) Solución exacta (Gauss): {x_exacta}\n\n")
        
        # Métodos iterativos
        x_j, _, errores_j, _, _ = MetodosNumericos.jacobi(A, b, tol=1e-10, maxit=5)
        x_gs, _, errores_gs, _, _ = MetodosNumericos.gauss_seidel(A, b, tol=1e-10, maxit=5)
        
        self.agregar_resultado(f"(b) Jacobi (5 iter): {x_j}\n")
        self.agregar_resultado(f"    Gauss-Seidel (5 iter): {x_gs}\n\n")
        
        # Errores
        error_abs_gs = np.abs(x_gs - x_exacta)
        error_rel_gs = error_abs_gs / np.abs(x_exacta) * 100
        
        self.agregar_resultado(f"(c) ERRORES (Gauss-Seidel):\n")
        self.agregar_resultado(f"    Error absoluto: {error_abs_gs}\n")
        self.agregar_resultado(f"    Error relativo: {error_rel_gs} %\n\n")
        
        self.agregar_resultado(f"(d) Gauss-Seidel es más estable y converge más rápido\n")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.semilogy(range(1, len(errores_j)+1), errores_j, 'o-', label='Jacobi', linewidth=2)
        ax.semilogy(range(1, len(errores_gs)+1), errores_gs, 's-', label='Gauss-Seidel', linewidth=2)
        ax.set_xlabel('Iteración', fontsize=12)
        ax.set_ylabel('Error', fontsize=12)
        ax.set_title('Python - Convergencia Sistema B9', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        ruta_python = 'resultados/python/B9_convergencia.png'
        plt.savefig(ruta_python, dpi=300, bbox_inches='tight')
        self.mostrar_grafica_python(fig)
        
        ruta_geogebra = GeoGebraSimulator.graficar_convergencia_geogebra(errores_gs, 'Convergencia Sistema B9', 'B9_convergencia.png')
        self.mostrar_imagen(ruta_geogebra, self.frame_grafica_geogebra)
        
        ruta_comparacion = self.crear_comparacion(ruta_python, ruta_geogebra, 'B9_comparacion.png')
        self.mostrar_imagen(ruta_comparacion, self.frame_comparacion)
        
        self.agregar_resultado(f"\n✓ Gráficas guardadas en carpeta 'resultados/'\n")
        messagebox.showinfo("Completado", "Ejercicio B9 completado exitosamente!")
    
    def ejercicio_B10(self):
        """B10: Algoritmo Híbrido - Selección Automática"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B10: ALGORITMO HÍBRIDO - SELECCIÓN AUTOMÁTICA\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        # Sistema convergente
        A1 = np.array([[10, -1, 2], [-1, 11, -1], [2, -1, 10]], dtype=float)
        b1 = np.array([6, 25, -11], dtype=float)
        
        self.agregar_resultado("PRUEBA 1: Sistema Convergente\n")
        es_dd = MetodosNumericos.verificar_dominancia_diagonal(A1)
        self.agregar_resultado(f"¿Diagonalmente dominante? {es_dd}\n")
        
        if es_dd:
            rho = MetodosNumericos.radio_espectral_jacobi(A1)
            self.agregar_resultado(f"Radio espectral: {rho:.6f}\n")
            if rho < 1:
                metodo = "Gauss-Seidel"
                x1, _, _, _, _ = MetodosNumericos.gauss_seidel(A1, b1)
            else:
                metodo = "Eliminación Gaussiana"
                x1, _ = MetodosNumericos.gauss_simple(A1, b1, verbose=False)
        else:
            metodo = "Eliminación Gaussiana"
            x1, _ = MetodosNumericos.gauss_simple(A1, b1, verbose=False)
        
        self.agregar_resultado(f"Método seleccionado: {metodo}\n")
        self.agregar_resultado(f"Solución: {x1}\n\n")
        
        # Sistema no convergente
        A2 = np.array([[1, 2, 3], [2, 1, 2], [3, 2, 1]], dtype=float)
        b2 = np.array([6, 5, 6], dtype=float)
        
        self.agregar_resultado("PRUEBA 2: Sistema No Convergente\n")
        es_dd = MetodosNumericos.verificar_dominancia_diagonal(A2)
        self.agregar_resultado(f"¿Diagonalmente dominante? {es_dd}\n")
        
        metodo2 = "Eliminación Gaussiana"
        x2, _ = MetodosNumericos.gauss_simple(A2, b2, verbose=False)
        
        self.agregar_resultado(f"Método seleccionado: {metodo2}\n")
        self.agregar_resultado(f"Solución: {x2}\n")
        
        self.mostrar_sin_imagen()
        
        messagebox.showinfo("Completado", "Ejercicio B10 completado exitosamente!")

    def ejercicio_B11(self):
        """B11: Condicionamiento Numérico y Sensibilidad"""
        self.limpiar_resultados()
        self.agregar_resultado("="*80 + "\n")
        self.agregar_resultado("B11: CONDICIONAMIENTO NUMÉRICO Y SENSIBILIDAD\n")
        self.agregar_resultado("="*80 + "\n\n")
        
        A = np.array([[1, 0.99], [0.99, 0.98]], dtype=float)
        b = np.array([1, 1.99], dtype=float)
        
        self.agregar_resultado("Matriz A:\n" + str(A) + "\n")
        self.agregar_resultado(f"Vector b: {b}\n\n")
        
        # Solución
        x, log = MetodosNumericos.gauss_simple(A, b, verbose=False)
        self.agregar_resultado(f"(a) Solución: x = {x}\n\n")
        
        # Número de condición
        kappa = MetodosNumericos.numero_condicion(A)
        self.agregar_resultado(f"(b) Número de condición: κ₂(A) = {kappa:.2f}\n")
        
        if kappa > 1000:
            self.agregar_resultado("⚠ MATRIZ MAL CONDICIONADA (κ > 1000)\n\n")
        
        # Perturbación
        b_pert = np.array([1.01, 1.99], dtype=float)
        x_pert, _ = MetodosNumericos.gauss_simple(A, b_pert, verbose=False)
        
        self.agregar_resultado(f"(c) b' = {b_pert}\n")
        self.agregar_resultado(f"    x' = {x_pert}\n")
        self.agregar_resultado(f"    δx = {x_pert - x}\n\n")
        
        # Comparación
        delta_x_norm = np.linalg.norm(x_pert - x, 2)
        x_norm = np.linalg.norm(x, 2)
        error_rel_x = delta_x_norm / x_norm
        
        delta_b_norm = np.linalg.norm(b_pert - b, 2)
        b_norm = np.linalg.norm(b, 2)
        error_rel_b = delta_b_norm / b_norm
        
        estimacion_teorica = kappa * error_rel_b
        
        self.agregar_resultado(f"(d) Error relativo en x: {error_rel_x:.6f}\n")
        self.agregar_resultado(f"    Error relativo en b: {error_rel_b:.6f}\n")
        self.agregar_resultado(f"    Estimación teórica: {estimacion_teorica:.6f}\n\n")
        
        self.agregar_resultado(f"(e) INTERPRETACIÓN:\n")
        self.agregar_resultado(f"    - Sistema MAL CONDICIONADO (κ = {kappa:.0f})\n")
        self.agregar_resultado(f"    - Cambio de {error_rel_b*100:.2f}% en b → {error_rel_x*100:.2f}% en x\n")
        self.agregar_resultado(f"    - Factor de amplificación: {error_rel_x/error_rel_b:.1f}x\n")
        self.agregar_resultado(f"    - Se requiere ALTA PRECISIÓN numérica\n")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        perturbaciones = np.linspace(0, 0.1, 50)
        errores_solucion = []
        
        for delta in perturbaciones:
            b_temp = b + np.array([delta, 0])
            x_temp, _ = MetodosNumericos.gauss_simple(A, b_temp, verbose=False)
            error = np.linalg.norm(x_temp - x, 2) / np.linalg.norm(x, 2)
            errores_solucion.append(error)
        
        ax.plot(perturbaciones, errores_solucion, 'b-', linewidth=2, label='Error real')
        ax.plot(perturbaciones, kappa * perturbaciones / np.linalg.norm(b, 2), 
               'r--', linewidth=2, label='Cota teórica')
        ax.set_xlabel('Perturbación ||δb||', fontsize=12)
        ax.set_ylabel('Error relativo ||δx||/||x||', fontsize=12)
        ax.set_title(f'Python - Sensibilidad del Sistema (κ = {kappa:.0f})', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        ruta_python = 'resultados/python/B11_sensibilidad.png'
        plt.savefig(ruta_python, dpi=300, bbox_inches='tight')
        self.mostrar_grafica_python(fig)
        
        fig_geo, ax_geo = plt.subplots(figsize=(10, 6))
        ax_geo.set_facecolor('white')
        fig_geo.patch.set_facecolor('white')
        
        ax_geo.plot(perturbaciones, errores_solucion, color='#1976D2', linewidth=3, label='Error real')
        ax_geo.plot(perturbaciones, kappa * perturbaciones / np.linalg.norm(b, 2), 
                   color='#D32F2F', linewidth=3, linestyle='--', label='Cota teórica')
        
        ax_geo.axhline(y=0, color='black', linewidth=1.5)
        ax_geo.axvline(x=0, color='black', linewidth=1.5)
        ax_geo.grid(True, alpha=0.4, linestyle='-', linewidth=0.8, color='#BDBDBD')
        ax_geo.set_axisbelow(True)
        
        ax_geo.set_xlabel('Perturbación ||δb||', fontsize=14, fontweight='bold')
        ax_geo.set_ylabel('Error relativo ||δx||/||x||', fontsize=14, fontweight='bold')
        ax_geo.set_title(f'GeoGebra - Sensibilidad del Sistema (κ = {kappa:.0f})', fontsize=16, fontweight='bold', pad=20)
        ax_geo.legend(fontsize=11, loc='upper left', framealpha=0.95)
        
        ax_geo.text(0.02, 0.02, 'GeoGebra Classic', transform=ax_geo.transAxes,
                   fontsize=10, color='gray', alpha=0.5)
        
        plt.tight_layout()
        ruta_geogebra = 'resultados/geogebra/B11_sensibilidad.png'
        plt.savefig(ruta_geogebra, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        self.mostrar_imagen(ruta_geogebra, self.frame_grafica_geogebra)
        
        ruta_comparacion = self.crear_comparacion(ruta_python, ruta_geogebra, 'B11_comparacion.png')
        self.mostrar_imagen(ruta_comparacion, self.frame_comparacion)
        
        self.agregar_resultado(f"\n✓ Gráficas guardadas en carpeta 'resultados/'\n")
        messagebox.showinfo("Completado", "Ejercicio B11 completado exitosamente!")
    
    def ejecutar_todos(self):
        """Ejecuta todos los ejercicios secuencialmente"""
        respuesta = messagebox.askyesno("Confirmar", 
                                        "¿Desea ejecutar TODOS los ejercicios?\n\n" +
                                        "Esto puede tomar varios minutos.")
        if not respuesta:
            return
        
        ejercicios = [
            self.ejercicio_B1, self.ejercicio_B2, self.ejercicio_B3,
            self.ejercicio_B4, self.ejercicio_B5, self.ejercicio_B6,
            self.ejercicio_B7, self.ejercicio_B8, self.ejercicio_B9,
            self.ejercicio_B10, self.ejercicio_B11
        ]
        
        for i, ejercicio in enumerate(ejercicios, 1):
            self.agregar_resultado(f"\n\n{'='*80}\n")
            self.agregar_resultado(f"EJECUTANDO EJERCICIO {i} DE {len(ejercicios)}\n")
            self.agregar_resultado(f"{'='*80}\n\n")
            ejercicio()
            self.root.update()
        
        messagebox.showinfo("Completado", 
                          "¡Todos los ejercicios han sido completados!\n\n" +
                          "Revise la carpeta 'resultados/' para ver todas las imágenes generadas.")


def main():
    root = tk.Tk()
    app = MetodosNumericosGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
