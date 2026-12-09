import os
import re
import sys
import io
import gc
import time
import hashlib
import queue
import tempfile
import threading
import unicodedata
import multiprocessing
from urllib.parse import urlsplit
from datetime import datetime
from pathlib import Path
from difflib import SequenceMatcher
from functools import lru_cache
from collections import Counter
from contextlib import closing
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import base64
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

try:
    from tkinterdnd2 import DND_FILES as _DND_FILES, TkinterDnD as _TkinterDnD
    _TIENE_DND = True
except Exception:
    _DND_FILES = None
    _TkinterDnD = None
    _TIENE_DND = False

import pymupdf as fitz
from PIL import Image, ImageFilter, ImageOps, ImageEnhance, ImageChops

try:
    import numpy as _np
    import cv2 as _cv2
    _TIENE_CV2 = True
except ImportError:
    _np = None
    _cv2 = None
    _TIENE_CV2 = False

# Preparación de DLL y modelos para el EXE portable.
# Debe ejecutarse antes de importar Indra OCR / ONNX Runtime.
_DLL_DIRECTORY_HANDLES = []

if getattr(sys, "_MEIPASS", None):
    _BASE_MEIPASS = sys._MEIPASS

    if hasattr(os, "add_dll_directory"):
        for _sub in ("", os.path.join("onnxruntime", "capi"), "pyzbar"):
            _ruta_dll = os.path.join(_BASE_MEIPASS, _sub)
            if os.path.isdir(_ruta_dll):
                try:
                    _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(_ruta_dll))
                except OSError:
                    pass

    _RUTA_MODELOS_INDRA = os.path.join(_BASE_MEIPASS, "indra_models")
    if os.path.isdir(_RUTA_MODELOS_INDRA):
        os.environ["INDRA_OCR_MODEL_DIR"] = _RUTA_MODELOS_INDRA


try:
    import indra_ocr as _indra_ocr
    _TIENE_INDRA = True
except ImportError:
    _indra_ocr = None
    _TIENE_INDRA = False

# Lectura opcional de códigos de barras lineales (pyzbar/ZBar).
try:
    from pyzbar.pyzbar import decode as _decode_barcodes, ZBarSymbol
    _TIENE_PYZBAR = True
except Exception:
    _decode_barcodes = None
    ZBarSymbol = None
    _TIENE_PYZBAR = False


def recurso_path(ruta_relativa):
    if hasattr(sys, '_MEIPASS'):
        base_path = sys._MEIPASS
    else:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, ruta_relativa)


# ============================================================
# Configuración
# ============================================================

NOMBRE_PREFIJO = "SB26-CGDCTS"
DPI_OCR = 250
INE_ESPERADAS = 5
CURP_ESPERADAS = 5

UMBRAL_PIXELES_OSCUROS = 0.02
DPI_REFORZADO_BAJO = 200
DPI_REFORZADO_ALTO = 250
DPI_RECORTE = 250
OCR_TIMEOUT_SEG = 90

UMBRAL_DENSO_OCUPACION = 0.60
UMBRAL_DENSO_COBERTURA = 0.70
UMBRAL_COMPACTO_OCUPACION = 0.40
UMBRAL_DIFERENCIA_TINTA = 45

DUDOSAS_A_CARPETA_REVISAR = False
MIN_PUNTAJE_CURP_TOLERANTE = 4
MAX_CHARS_TOLERANTE = 12000
MAX_CHARS_TEXTO_CORTO = 1500
UMBRAL_RECORTE_ENORME = 0.70

BASURA_RATIO_CHAR_DOMINANTE = 0.40
BASURA_RATIO_LETRAS_MIN = 0.35
BASURA_LINEA_RATIO_DOMINANTE = 0.55

QR_DENSIDAD_MIN = 0.35
QR_FRACCION_MIN = 0.015
QR_FRACCION_MAX = 0.25
QR_DENS_GLOBAL_MAX = 0.25

N_CORES_MAX = max(1, multiprocessing.cpu_count() or 4)
N_CORES_DEFECTO = max(1, min(6, N_CORES_MAX))

# Identidad visual institucional (tomada de la interfaz 2.3.57)
COLOR_FONDO = "#1A1215"
COLOR_PANEL = "#26191E"
COLOR_GUINDA = "#691C32"
COLOR_GUINDA_HOVER = "#8A2442"
COLOR_ACENTO = "#BC955C"
COLOR_TEXTO = "#F5F0F2"
COLOR_TEXTO_SEC = "#C8B8BE"
COLOR_EXITO = "#2E7D32"
COLOR_ALERTA = "#D84315"
COLOR_LOG = "#120C0E"

os.environ["OMP_THREAD_LIMIT"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

_RES = getattr(Image, "Resampling", Image)
RES_BILINEAR = _RES.BILINEAR
RES_BOX = _RES.BOX


# ============================================================
# Motor Indra OCR (reemplazo completo de Tesseract)
# ============================================================

class MotorIndraOCR:
    """Envoltorio thread-safe para Indra OCR (una sesión ONNX por hilo)."""

    def __init__(self, threads=1):
        if not _TIENE_INDRA:
            raise RuntimeError(
                "No se encontró 'indra_ocr'. Instálalo en WinPython con:\npython -m pip install indra-ocr"
            )
        self.threads = max(1, int(threads))
        self._tls = threading.local()
        self._obtener_sesion()

    def _obtener_sesion(self):
        conv = getattr(self._tls, "conv", None)
        if conv is None:
            conv = _indra_ocr.load(threads=self.threads)
            self._tls.conv = conv
        return conv

    def _a_array(self, imagen):
        if _np is not None:
            if imagen.mode != "L":
                imagen = ImageOps.grayscale(imagen)
            return _np.asarray(imagen, dtype=_np.uint8)
        return imagen.convert("RGB")

    def leer_imagen(self, imagen):
        if imagen is None:
            return ""
        entrada = self._a_array(imagen)
        resultado = self._obtener_sesion().ocr(entrada)
        texto = getattr(resultado, "text", None)
        if texto:
            return texto
        markdown = getattr(resultado, "markdown", None)
        if markdown:
            return markdown
        lineas = getattr(resultado, "lines", None)
        if lineas:
            partes = []
            for ln in lineas:
                t = getattr(ln, "text", None) if not isinstance(ln, str) else ln
                if t:
                    partes.append(t)
            return "\n".join(partes)
        return str(resultado or "")


_MOTOR_INDRA_GLOBAL = None
_MOTOR_INDRA_LOCK = threading.Lock()


def obtener_motor_indra(threads=1):
    global _MOTOR_INDRA_GLOBAL
    with _MOTOR_INDRA_LOCK:
        if _MOTOR_INDRA_GLOBAL is None:
            _MOTOR_INDRA_GLOBAL = MotorIndraOCR(threads=threads)
        return _MOTOR_INDRA_GLOBAL


def configurar_ocr():
    """Inicializa y verifica Indra OCR sin dependencias de Tesseract."""
    motor = obtener_motor_indra(threads=1)
    return motor


def _ocr_indra(imagen, motor=None):
    try:
        m = motor if isinstance(motor, MotorIndraOCR) else obtener_motor_indra(threads=1)
        return m.leer_imagen(imagen) or ""
    except Exception:
        return ""


def _valores(img):
    if _TIENE_CV2:
        try:
            return _np.asarray(img).ravel().tolist()
        except Exception:
            pass
    f = getattr(img, "get_flattened_data", None)
    return list(f()) if f else list(img.getdata())


def _aplicar_cores(n):
    """Devuelve el número de hilos de página."""
    try:
        n = int(n)
    except Exception:
        n = N_CORES_DEFECTO
    if n < 1:
        n = 1
    if n > N_CORES_MAX:
        n = N_CORES_MAX
    os.environ["OMP_THREAD_LIMIT"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    if _TIENE_CV2:
        _cv2.setNumThreads(1)
    return n


# ============================================================
# Normalización (con caché)
# ============================================================

def quitar_acentos(texto):
    if not texto:
        return ""
    texto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


_REEMPLAZOS_NORM = {
    "\r": " ", "\n": " ", "\t": " ",
    "“": '"', "”": '"', "‘": "'", "’": "'",
    "«": "<<", "»": ">>", "‹": "<", "›": ">",
    "≪": "<<", "＜": "<", "﹤": "<",
}
_PATRON_ESPACIOS = re.compile(r"\s+")
_PATRON_COMPACTO = re.compile(r"[^A-Z0-9<]")
_PATRON_PALABRAS = re.compile(r"[A-Z0-9]+")


@lru_cache(maxsize=1024)
def _normalizar_texto_cached(texto):
    if not texto:
        return ""
    texto = texto.upper()
    texto = quitar_acentos(texto)
    for o, d in _REEMPLAZOS_NORM.items():
        texto = texto.replace(o, d)
    return _PATRON_ESPACIOS.sub(" ", texto).strip()


def normalizar_texto(texto):
    return _normalizar_texto_cached(texto)


@lru_cache(maxsize=1024)
def _texto_compacto_cached(texto):
    return _PATRON_COMPACTO.sub("", _normalizar_texto_cached(texto))


def texto_compacto(texto):
    return _texto_compacto_cached(texto)


def obtener_palabras(texto):
    return _PATRON_PALABRAS.findall(_normalizar_texto_cached(texto))


def contiene(texto, frase):
    return _normalizar_texto_cached(frase) in _normalizar_texto_cached(texto)


def cuenta_coincidencias(texto, frases):
    return sum(1 for f in frases if contiene(texto, f))


def contiene_tolerante(compacto, palabra, max_err):
    if palabra in compacto:
        return True
    n = len(palabra)
    if n == 0 or len(compacto) < n:
        return False
    for i in range(len(compacto) - n + 1):
        errores = 0
        for a, b in zip(compacto[i:i + n], palabra):
            if a != b:
                errores += 1
                if errores > max_err:
                    break
        else:
            return True
    return False


def frase_en_texto(texto_norm, texto_compacto_str, frase):
    frase_norm = _normalizar_texto_cached(frase)
    if frase_norm in texto_norm:
        return True
    frase_compact = _texto_compacto_cached(frase)
    if frase_compact and frase_compact in texto_compacto_str:
        return True
    return False


def coincidencia_secuencial(texto, frase):
    palabras_texto = _PATRON_PALABRAS.findall(_normalizar_texto_cached(texto))
    palabras_frase = [p for p in _PATRON_PALABRAS.findall(_normalizar_texto_cached(frase))
                      if len(p) >= 3 or p.isdigit()]
    if not palabras_frase:
        return 0.0
    posicion = 0
    encontradas = 0
    for palabra in palabras_frase:
        while posicion < len(palabras_texto):
            if palabras_texto[posicion] == palabra:
                encontradas += 1
                posicion += 1
                break
            posicion += 1
    return encontradas / len(palabras_frase)


_PATRON_PALABRA_BOUND = {}


def contiene_palabra(texto, palabra):
    texto_n = _normalizar_texto_cached(texto)
    patron = _PATRON_PALABRA_BOUND.get(palabra)
    if patron is None:
        patron = re.compile(r"(?<![A-Z0-9])" + re.escape(palabra) + r"(?![A-Z0-9])")
        _PATRON_PALABRA_BOUND[palabra] = patron
    return patron.search(texto_n) is not None


# ============================================================
# SOLICITUD (adaptado a Indra OCR)
# ============================================================

SOLICITUD_EXCLUSIONES_ENCABEZADO = [
    "ACTA DE CONFORMACION DEL COMITE PARA EL BIENESTAR",
    "ACTA DE ASAMBLEA",
    "EN EL MARCO DEL PROGRAMA DE OBRA COMUNITARIA",
]


def detectar_exclusion_encabezado(texto):
    cabecera = _normalizar_texto_cached(texto)[:300]
    for frase in SOLICITUD_EXCLUSIONES_ENCABEZADO:
        if _normalizar_texto_cached(frase) in cabecera:
            return True
    return False


def evidencia_solicitud(texto):
    """Distingue la petición de ingreso de oficios que citan el programa."""
    t = _texto_compacto_cached(texto)
    cabecera = t[:650]
    if not cabecera:
        return False, False

    otro_asunto = re.search(
        r"SOLICITUDDE(?:AUT[O0]RIZACI[O0]N|SUFICIENCIA|LIBERACI[O0]N|"
        r"PAGO|MINISTRACI[O0]N|EMISI[O0]N)|ASUNTOAVISODEINICIO|"
        r"^(?:.{0,70})?(?:ANEXO[A-Z0-9]{0,3})?ACTADE(?:CONFORMACI[O0]N|ASAMBLEA)|"
        r"^(?:.{0,95})?CARTACOMPROMISO",
        cabecera[:400],
    )
    if otro_asunto:
        return False, False

    asunto = bool(re.search(r"ASUNT[O0][A-Z0-9]{0,5}S[O0]LICI[T7][UÚ]D", cabecera))
    if not asunto and "ASUNT" in cabecera:
        asunto = contiene_tolerante(cabecera, "ASUNTOSOLICITUD", 2)
    ingreso = bool(re.search(r"S[O0]LICI[A-Z0-9]{2,6}D[E3](?:I[NM]|M)GRES", cabecera))
    if not ingreso and "SOLICI" in cabecera:
        ingreso = contiene_tolerante(cabecera, "SOLICITUDDEINGRESO", 2)
    programa = any(f in t for f in ("OBRACOMUNITARIA", "PORAMORAPUEBLA"))
    peticion = bool(re.search(
        r"INGRESARALPROGRA|CONSIDERAD[OA].{0,19}INGRES|CONSIDERADOSUINGRES|"
        r"INCLUIRME(?:[DC]ENTRO|EN)|SO?LICITO.{0,35}SUAPOYO|"
        r"PRESENTARELPROYE[CG][T7][O0]|QUESEACONSIDERAD.{0,42}PROGRAM",
        t,
    ))
    representante = bool(re.search(
        r"PRESIDEN[A-Z0-9]{0,12}DE(?:LA|L)?(?:MESA|COB(?:[ILY1]|DE)|COMIT)|"
        r"COMITEPARAELBIENESTAR|MESADIRECTIVA", t
    ))
    destinatario = bool(re.search(r"SECRETARIADE[BD]I?ENESTAR|TRAZABILIDADSOCIAL", t))
    cierre = any(f in t for f in ("ATENTAMENTE", "AGRADEZCODEANTEMANO",
                                  "FAVORABLERESPUESTA", "DOCUMENTACIONSOPORTE",
                                  "INFORMACIONSOPORTE"))
    inclusion_explicita = bool(re.search(r"INCLUIRME(?:[DC]ENTRODEL|ENEL)PROGRA", t))
    confirmada = programa and (
        (ingreso and (peticion or (representante and destinatario)))
        or (asunto and peticion and (representante or destinatario or cierre))
        or ("ASUNT" in cabecera and inclusion_explicita and cierre and
            (representante or (destinatario and "PRESENTE" in t)))
    )
    return bool(confirmada), bool(asunto or ingreso or (programa and peticion))


def indicios_solicitud_tenue(texto):
    compacto = _texto_compacto_cached(texto)
    return ("PRESENTE" in compacto[:850]
            and bool(re.search(r"ASU[NI]T", compacto[:650]))
            and bool(re.search(r"T(?:IT|RI|I|H)ULAR", compacto[:850])))


def confirmar_solicitud_tenue(texto):
    """Exige el oficio, la petición explícita y la firma del representante."""
    if not indicios_solicitud_tenue(texto):
        return False
    compacto = _texto_compacto_cached(texto)
    if re.search(r"CARTACOMPROMISO|RECIBODEENTREGA|ACTADE(?:CONFORMACION|ASAMBLEA)|"
                 r"SOLICITUDDEAUTORIZACION|SOLICITUDDESUFICIENCIA", compacto[:650]):
        return False
    peticion = re.search(r"INCLUIRME[A-Z0-9]{0,16}PROGRA[A-Z0-9]{0,20}COMUNITARI", compacto)
    if not peticion:
        return False
    firma = compacto[peticion.end():]
    return bool(re.search(r"ATENTAMENTE.{0,350}PRESIDENTEDEL.{0,20}PROYEC", firma))


def recuperar_oficio_tenue(imagen, motor):
    """Una lectura adicional del cuerpo y la firma, con contraste local (Indra OCR)."""
    ancho, alto = imagen.size
    zona = imagen.crop((int(ancho * .07), int(alto * .09),
                        int(ancho * .94), int(alto * .77)))
    fondo = zona.filter(ImageFilter.BoxBlur(22))
    realce = ImageChops.subtract(zona, fondo, offset=225)
    corregida = ImageOps.autocontrast(realce, cutoff=2)
    texto = _ocr_indra(corregida, motor)
    if evidencia_solicitud(texto)[0] or confirmar_solicitud_tenue(texto):
        return texto
    return None


def analizar_solicitud_escaneada(pagina, motor, etapa, stop_event=None):
    """Lee usando Indra OCR en orientación original o invertida."""
    def leer(imagen):
        texto = _ocr_indra(imagen, motor)
        valida, pista = evidencia_solicitud(texto)
        return texto, valida, pista or indicios_solicitud_tenue(texto)

    def detenida():
        return stop_event is not None and stop_event.is_set()

    if detenida():
        return None
    etapa("OCR de solicitud")
    pix = pagina.get_pixmap(dpi=230, colorspace=fitz.csGRAY, alpha=False)
    img_base = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    texto, valida, pista = leer(img_base)
    if valida:
        return texto

    normalizado = _normalizar_texto_cached(texto)
    clara = (es_carta_compromiso(texto) or es_acta_nacimiento(texto)
             or marcas_ine_fuertes(normalizado) or es_curp_exacto(normalizado)
             or clasificar_comprobante(texto)
             or any(marca in normalizado[:450] for marca in (
                 "ACTA DE CONFORMACION", "LISTA DE ASISTENCIA", "EVIDENCIA FOTOGRAFICA",
                 "CARATULA DE DATOS GENERALES", "PRESUPUESTO DETALLADO", "RESPONSIVA TECNICA",
                 "RECIBO DE ENTREGA DE AYUDA SOCIAL", "CONSTANCIA DE SITUACION FISCAL",
                 "SOLICITUD DE AUTORIZACION DE RECURSOS", "SOLICITUD DE SUFICIENCIA PRESUPUESTAL")))
    if (clara and not pista) or detenida():
        return None

    def reforzar(invertida, lectura):
        etapa("Reforzando contraste de solicitud")
        imagen = imagen_acta(pagina, 300)
        if invertida:
            imagen = imagen.transpose(Image.Transpose.ROTATE_180)
        if indicios_solicitud_tenue(lectura):
            return recuperar_oficio_tenue(imagen, motor)
        realce = ImageChops.subtract(imagen, imagen.filter(ImageFilter.BoxBlur(18)), offset=225)
        corregida = ImageOps.autocontrast(realce, cutoff=2)
        recuperado, valida, _ = leer(corregida)
        return recuperado if valida else None

    if pista:
        recuperado = reforzar(invertida=False, lectura=texto)
        if recuperado:
            return recuperado

    if detenida():
        return None
    etapa("Comprobando solicitud con giro de 180°")
    girada = img_base.transpose(Image.Transpose.ROTATE_180)
    girado, valida, pista_giro = leer(girada)
    if valida:
        return girado

    if not pista and not detenida() and (
            pista_giro or len(_PATRON_PALABRAS.findall(normalizado)) < 35):
        return reforzar(invertida=pista_giro, lectura=girado if pista_giro else texto)
    return None


# ============================================================
# CURP (MOTOR DE TEXTO/PÁRRAFOS DEL CLASIFICADOR EXCLUSIVO CURP)
# ============================================================

CURP_PARRAFOS = [
    ("PARRAFO_1",
     "El derecho a la identidad está consagrado en nuestra "
     "Constitución. En la Secretaría de Gobernación trabajamos "
     "todos los días para garantizar que las y los mexicanos "
     "gocen de este derecho plenamente; y de esta forma puedan "
     "acceder de manera más sencilla a trámites y servicios."),
    ("PARRAFO_2",
     "Nuestro objetivo es que el uso y adopción de la Clave "
     "Única de Registro de Población (CURP) permita a la población "
     "tener una sola llave de acceso a servicios gubernamentales, "
     "ser atendida rápidamente y poder realizar trámites desde "
     "cualquier computadora con acceso a internet dentro o fuera "
     "del país."),
    ("PARRAFO_3",
     "Nuestro compromiso es que la identidad de cada persona esté "
     "protegida y segura, por ello contamos con los máximos "
     "estándares para la protección de tos datos personales. "
     "En este marco, es importante que verifiques que la "
     "información contenida en la constancia anexa sea correcta "
     "para contribuir construcción de un registro fiel y "
     "confiable de la identidad de la población."),
    ("PARRAFO_4",
     "Estamos a sus órdenes para cualquier aclaración o duda "
     "sobre la conformación de su clave en TELCURP marcando el "
     "800 911 11 11"),
    ("PARRAFO_5",
     "La Impresión de la constancia CURP en papel bond, "
     "a color a blanca y negro, es válida y debe ser aceptada "
     "para realizar todo trámite."),
    ("PARRAFO_6", "TRÁMITE GRATUITO"),
    ("PARRAFO_7",
     "Los datos personales recabados, incorporados y tratados "
     "en la Base de Datos Nacional de la Clave Única de Registro "
     "de Población son utilizados para la asignación y gestión "
     "de la Clave Única de Registro de Población, en cumplimiento "
     "a las funciones y atribuciones de la Dirección General del "
     "Registro Nacional de Población e Identidad RENAPO de la "
     "Secretaria de Gobernación. La persona titular de los datos "
     "personales podrá ejercer sus derechos ARCOP a través de la "
     "Unidad de Transparencia de la Secretaria de Gobernación, "
     "enviando correo electrónico a "
     "unidad_transparencia@segob.gob.mx o de manera personal "
     "en la calle Abraham González no.50, Planta Baja, Col. "
     "Juárez, Cuauhtémoc, Ciudad de México, C.P. 06600. "
     "En RENAPO protegemos y salvaguardamos tus datos personales. "
     "Consulta la versión integral de nuestro Aviso de Privacidad "
     "en www.gob.mx/segob/renapo"),
]

CURP_ENCABEZADO_FRASES = [
    "ESTADOS UNIDOS MEXICANOS",
    "CONSTANCIA DE LA CLAVE UNICA DE REGISTRO DE POBLACION",
]

CURP_MARCADORES_UNICOS = [
    "TELCURP",
    "800 911 11 11",
    "880 911 11 11",
    "SOY MEXICO",
    "ARCOP",
    "TRAMITE GRATUITO",
    "CURP CERTIFICADA",
    "VERIFICADA CON EL REGISTRO CIVIL",
    "BASE DE DATOS NACIONAL",
    "ROSA ICELA RODRIGUEZ",
    "ABRAHAM GONZALEZ",
    "DERECHO A LA IDENTIDAD",
    "LLAVE DE ACCESO",
    "PAPEL BOND",
]


def detectar_encabezado_curp(texto):
    texto_n = _normalizar_texto_cached(texto)
    texto_c = _texto_compacto_cached(texto)
    for frase in CURP_ENCABEZADO_FRASES:
        if frase_en_texto(texto_n, texto_c, frase):
            continue
        if coincidencia_secuencial(texto_n, frase) < 0.70:
            return False
    return True


def detectar_parrafos_curp(texto):
    texto_n = _normalizar_texto_cached(texto)
    texto_c = _texto_compacto_cached(texto)
    encontrados = []
    for numero, (nombre, parrafo) in enumerate(CURP_PARRAFOS, start=1):
        if numero == 6:
            if (contiene_palabra(texto, "TRAMITE")
                    and contiene_palabra(texto, "GRATUITO")):
                pos = texto_n.find("TRAMITE")
                encontrados.append((numero, pos if pos >= 0 else 0))
            continue
        if frase_en_texto(texto_n, texto_c, parrafo):
            detectado = True
        else:
            detectado = coincidencia_secuencial(texto_n, parrafo) >= 0.55
        if detectado:
            palabras = [p for p in _PATRON_PALABRAS.findall(_normalizar_texto_cached(parrafo)) if len(p) >= 4]
            pos = -1
            for p in palabras[:5]:
                pos = texto_n.find(p)
                if pos >= 0:
                    break
            encontrados.append((numero, pos if pos >= 0 else 0))
    encontrados.sort(key=lambda x: x[1])
    return [num for num, _ in encontrados]


def contar_inversiones(lista):
    if not lista:
        return 0
    inv = 0
    for i in range(len(lista) - 1):
        if lista[i] > lista[i + 1]:
            inv += 1
    return inv


_CURP_MARCADORES_TOLERANTES = [
    ("TELCURP", 1),
    ("8009111111", 1),
    ("SOYMEXICO", 1),
    ("ARCOP", 1),
    ("TRAMITEGRATUITO", 2),
    ("CURPCERTIFICADA", 2),
    ("VERIFICADACONELREGISTROCIVIL", 3),
    ("BASEDEDATOSNACIONAL", 2),
    ("ROSAICELARODRIGUEZ", 2),
    ("ABRAHAMGONZALEZ", 2),
    ("DERECHOALAIDENTIDAD", 2),
    ("LLAVEDEACCESO", 2),
]


def contar_marcadores_unicos(texto_n, texto_c):
    exactos = sum(1 for m in CURP_MARCADORES_UNICOS
                  if frase_en_texto(texto_n, texto_c, m))
    tolerantes = sum(1 for m, err in _CURP_MARCADORES_TOLERANTES
                     if contiene_tolerante(texto_c, m, err))
    return max(exactos, tolerantes)


def detectar_curp_por_parrafos(texto):
    """Evalúa primero las pruebas propias de la constancia CURP y solo descarta
    si es un documento exclusivo ajeno sin evidencia fuerte de CURP."""
    if not texto or len(texto.strip()) < 25:
        return False, 0, 0
    texto_n = _normalizar_texto_cached(texto)
    texto_c = _texto_compacto_cached(texto)
    tiene_encabezado = detectar_encabezado_curp(texto)
    parrafos = detectar_parrafos_curp(texto)
    cantidad = len(parrafos)
    inversiones = contar_inversiones(parrafos)
    marcadores = contar_marcadores_unicos(texto_n, texto_c)

    if not tiene_encabezado and marcadores == 0 and _es_exclusivo_otro_documento(texto):
        return False, 0, 0
    if _es_exclusivo_otro_documento(texto) and not (tiene_encabezado and marcadores >= 1):
        return False, 0, 0

    if tiene_encabezado and marcadores >= 2:
        return True, cantidad, marcadores
    if tiene_encabezado and cantidad >= 2:
        return True, cantidad, marcadores
    if cantidad >= 3 and inversiones <= 1:
        return True, cantidad, marcadores
    if cantidad >= 4 and inversiones <= 2:
        return True, cantidad, marcadores
    if cantidad >= 5:
        return True, cantidad, marcadores
    if tiene_encabezado and cantidad >= 1 and marcadores >= 1:
        return True, cantidad, marcadores
    if tiene_encabezado:
        return True, cantidad, marcadores
    return False, cantidad, marcadores


# ============================================================
# INE Y FORMATOS INSTITUCIONALES
# ============================================================

def es_texto_basura(texto):
    if not texto:
        return True
    t = _normalizar_texto_cached(texto)
    solo = re.sub(r"\s", "", t)
    if len(solo) < 30:
        return False
    n = len(solo)
    _, cnt = Counter(solo).most_common(1)[0]
    if cnt / n > BASURA_RATIO_CHAR_DOMINANTE:
        return True
    n_letras = sum(1 for ch in solo if ch.isalpha())
    if n_letras / n < BASURA_RATIO_LETRAS_MIN:
        return True
    if re.search(r"(\b\S{1,3}\b[\s\n]+){30,}", t):
        return True
    return False


def limpiar_texto_ocr(texto):
    if not texto:
        return ""
    limpias = []
    for linea in texto.split("\n"):
        l = linea.strip()
        if len(l) < 10:
            limpias.append(linea)
            continue
        solo = re.sub(r"\s", "", l)
        if not solo:
            continue
        _, cnt = Counter(solo).most_common(1)[0]
        if cnt / len(solo) > BASURA_LINEA_RATIO_DOMINANTE:
            continue
        limpias.append(linea)
    return "\n".join(limpias)


def es_caratula(texto):
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if (contiene(texto, "CARATULA DE DATOS GENERALES")
            or contiene_tolerante(comp, "CARATULADEDATOSGENERALES", 3)):
        return True
    medias = [
        "FOLIO", "FECHA DE ASAMBLEA", "FECHA DE SOLICITUD",
        "DATOS DEL PROYECTO", "NOMBRE DEL PROYECTO",
        "VERTIENTE", "RUBRO", "MONTO SOLICITADO", "APORTACION ESTATAL",
        "INTEGRANTES DE LA MESA DIRECTIVA", "INDICADORES GENERALES DEL MUNICIPIO",
        "DECLARATORIA DE ALERTA DE GENERO", "ZONA DE ATENCION PRIORITARIA",
        "IDENTIFICACION OFICIAL", "RESUMEN EJECUTIVO",
        "PRIMER APELLIDO", "SEGUNDO APELLIDO",
    ]
    return cuenta_coincidencias(texto, medias) >= 4


def es_acta_asamblea(texto):
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if (contiene(texto, "ACTA DE CONFORMACION DEL COMITE PARA EL BIENESTAR")
            or contiene_tolerante(comp, "ACTADECONFORMACIONDELCOMITEPARAELBIENESTAR", 5)):
        return True
    if contiene(texto,
                "DE LA SECRETARIA DE BIENESTAR DEL GOBIERNO DEL ESTADO DE PUEBLA"):
        return True
    if contiene(texto,
                "DE LA SECRETARIA DE BIENESTAR DEL GOBIERNO DEL ESTADO PUEBLA"):
        return True
    medias = [
        "COMITE PARA EL BIENESTAR", "COBI", "ASAMBLEA GENERAL",
        "MESA DIRECTIVA", "POR AMOR A PUEBLA",
        "Presidir las reuniones", "Convocar a Asamblea General",
        "Recibir y cobrar las ministraciones",
        "Padron de Beneficiarios", "Reglas de Operacion",
        "Lineamientos de Operacion",
    ]
    return cuenta_coincidencias(texto, medias) >= 3


def es_hoja_interior_acta_cobi(texto):
    """Detecta hojas interiores (págs. 2 a 9) del Acta de Conformación del COBI
    que ya no llevan el encabezado principal (ej. Untitled3.pdf y pág. 4 de CH18_CH_0020_4)."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if not comp:
        return False
    if tiene_mrz(comp) or any(m in comp for m in (
        "CREDENCIALPARAVOTAR", "INSTITUTONACIONALELECTORAL",
        "INSTITUTOFEDERALELECTORAL", "CLAVEDEELECTOR",
        "CONSTANCIADELACLAVEUNICA", "TELCURP", "CURPCERTIFICADA",
        "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO",
    )):
        return False
    if evidencia_solicitud(texto)[0] or es_carta_compromiso(texto):
        return False

    clausulas_acta = (
        ("CONFORMARANLAMESADIRECTIVADELCOMITEPARAELBIENESTAR", 4),
        ("ORGANODEREPRESENTACIONDEDICHOCOMITE", 3),
        ("ZONASDEATENCIONPRIORITARIAASEANURBANAS", 4),
        ("INTERSECCIONALIDADEINTERCULTURALIDAD", 3),
        ("AGOTARELORDENDELDIASEPROCEDEALPASEDELISTA", 4),
        ("PROPUESTAYNOMBRAMIENTODELOSINTEGRANTESDELAMESA", 4),
        ("DOMICILIOLEGALDELCOMITEPARAELBIENESTAR", 3),
        ("MECANISMOSDECORRESPONSABILIDADENTRELACOMUNIDAD", 4),
        ("CALENDARIODEEJECUCIONESYCONCLUSIONDELPROYECTO", 4),
        ("PROPUESTASELECCIONYVOTACIONDELPROYECTO", 4),
        ("PRESUPUESTOPARTICIPATIVOCONTROLYVIGILANCIASOCIAL", 4),
        ("DIRECTORIOGENERALDELOSMIEMBROSDELCOMITE", 4),
    )
    hits = sum(1 for pat, err in clausulas_acta if contiene_tolerante(comp, pat, err))
    if hits >= 2:
        return True
    if hits >= 1 and (
        any(k in comp for k in (
            "COMITEPARAELBIENESTAR", "OBRACOMUNITARIA", "PORAMORAPUEBLA",
            "MESADIRECTIVA", "ASAMBLEAGENERAL", "COBI",
            "PAGINA2DE9", "PAGINA3DE9", "PAGINA4DE9", "PAGINA5DE9",
            "PAGINA6DE9", "PAGINA7DE9", "PAGINA8DE9", "PAGINA9DE9",
        ))
        or contiene_tolerante(comp, "ESTEPROGRAMAESPUBLICOAJENOACUALQUIERPARTIDOPOLITICO", 5)
    ):
        return True
    return False


def es_lista_asistencia(texto):
    if contiene(texto, "LISTA DE ASISTENCIA"):
        return True
    medias = [
        "ANEXO AL ACTA DE CONFORMACION",
        "Comite para el Bienestar de la localidad",
        "del Municipio de",
        "Fecha:", "Nombre", "Firma", "Telefono", "No.",
    ]
    hits = cuenta_coincidencias(texto, medias)
    if contiene(texto, "ANEXO AL ACTA") and hits >= 4:
        return True
    return hits >= 6


def es_reporte_fotografico(texto, numero_pagina=None):
    """Identifica evidencia fotográfica de ASAMBLEA, no el REP-FOT técnico."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    anexo_acta = (
        contiene_tolerante(comp, "ANEXOALACTADECONFORMACION", 3)
        or contiene_tolerante(comp, "ACTADECONFORMACIONDELCOMITE", 3)
    )
    evidencia = (
        contiene_tolerante(comp, "EVIDENCIAFOTOGRAFICA", 2)
        or contiene_tolerante(comp, "DESCRIPCIONDELAEVIDENCIAFOTOGRAFICA", 3)
    )
    en_tramo_inicial = isinstance(numero_pagina, int) and 1 <= numero_pagina <= 15
    return bool(evidencia and (anexo_acta or en_tramo_inicial))


def es_formato_observaciones(texto):
    if contiene(texto, "FORMATO DE OBSERVACIONES"):
        return True
    if contiene(texto,
                "ANEXO AL ACTA DE CONFORMACION DEL COMITE PARA EL BIENESTAR"):
        if contiene(texto, "Observaciones"):
            return True
    return False


def es_cotizacion(texto):
    """Identifica cotizaciones comerciales para excluirlas de la extracción solicitada."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    return bool(re.search(r"COTIZACI[OÓ]N(?:ES)?", comp))


def es_cedula_profesional(texto):
    """Evita que una cédula profesional se confunda con un acta de nacimiento."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    titulo = ("CEDULAPROFESIONAL" in comp or
              contiene_tolerante(comp, "CEDULAPROFESIONAL", 2))
    institucion = any(m in comp for m in (
        "DIRECCIONGENERALDEPROFESIONES",
        "SECRETARIADEEDUCACIONPUBLICA",
        "REGISTRONACIONALDEPROFESIONISTAS",
        "PROFESIONES",
    ))
    return titulo and institucion


def detectar_formato_tecnico_2026(texto, numero_pagina=None):
    """Devuelve el formato técnico exacto usando títulos y anclas fijas del Excel 2026."""
    if not texto:
        return None
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if not comp:
        return None

    # No permitir que el detector técnico absorba documentos ciudadanos completos.
    if (tiene_mrz(comp)
            or any(m in comp for m in (
                "CREDENCIALPARAVOTAR", "INSTITUTONACIONALELECTORAL",
                "INSTITUTOFEDERALELECTORAL", "CLAVEDEELECTOR",
                "CONSTANCIADELACLAVEUNICA", "TELCURP", "CURPCERTIFICADA",
                "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO",
                "SOLICITUDDEINGRESO", "CARTACOMPROMISO",
            ))
            or evidencia_solicitud(texto)[0]
            or es_carta_compromiso(texto)):
        return None

    # Los campos variables, firmas y metadatos compartidos no identifican por sí solos.
    titulo_presupuesto = contiene_tolerante(comp, "PRESUPUESTODEPROYECTO", 2)
    columnas_presupuesto = sum(contiene_tolerante(comp, k, 2) for k in (
        "CONCEPTOSDETRABAJO", "UNIDADDEMEDIDA", "CANTIDADOVOLUMEN",
        "PRECIOSCOSTODIRECTO", "IMPORTE"
    ))
    if titulo_presupuesto and columnas_presupuesto >= 3:
        return "PRESUPUESTO_DETALLADO"

    if contiene_tolerante(comp, "NUMEROSGENERADORES", 2):
        anclas = sum(contiene_tolerante(comp, k, 2) for k in (
            "CONCEPTO", "UNIDAD", "LOCALIZACION", "LARGO", "ANCHO",
            "ALTO", "PZASFACTOR", "SUBTOTAL", "TOTAL"
        ))
        if anclas >= 4:
            return "NUMEROS_GENERADORES"

    if contiene_tolerante(comp, "CALENDARIODEEJECUCIONDEOBRA", 3):
        anclas = sum(contiene_tolerante(comp, k, 2) for k in (
            "MONTOPROGRAMADOSEMANAL", "MONTOPROGRAMADOMENSUAL",
            "1MES", "2MES", "3MES", "4MES", "SEMANA"
        ))
        if anclas >= 2:
            return "CALENDARIO_EJECUCION"

    if contiene_tolerante(comp, "REPORTEFOTOGRAFICO", 2):
        campos = sum(contiene_tolerante(comp, k, 2) for k in (
            "NOMBREDELPROYECTO", "FOLIO", "REGION", "MICRORREGION",
            "VERTIENTE", "MUNICIPIO", "LOCALIDAD", "RUBRO", "JUNTAAUXILIAR"
        ))
        if campos >= 5:
            return "EXPEDIENTE_TECNICO"

    if contiene_tolerante(comp, "CROQUISDELPROYECTO", 2):
        return "CROQUIS_PROYECTO"
    if contiene_tolerante(comp, "MACROLOCALIZACIONDELPROYECTO", 2):
        return "MACROLOCALIZACION_PROYECTO"
    if contiene_tolerante(comp, "MICROLOCALIZACIONDELPROYECTO", 2):
        return "MICROLOCALIZACION_PROYECTO"
    return None


def es_expediente_tecnico_2026(texto):
    """Compatibilidad: confirma únicamente formatos técnicos con anclas estructurales."""
    return detectar_formato_tecnico_2026(texto) is not None


def detectar_documento_programa_2026(texto, numero_pagina=None):
    """Identifica formatos administrativos/técnicos de Obra Comunitaria 'Por Amor a Puebla'
    (RRA, Acta de Conformación, Expediente Técnico, Oficios) por sus anclas propias,
    evitando falsos positivos por densidad y asignando el tipo real del documento."""
    if not texto:
        return None
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if not comp:
        return None

    # Nunca bloquear documentos ciudadanos ni solicitudes/cartas compromiso
    if (tiene_mrz(comp)
            or any(m in comp for m in (
                "CREDENCIALPARAVOTAR", "INSTITUTONACIONALELECTORAL",
                "INSTITUTOFEDERALELECTORAL", "CLAVEDEELECTOR",
                "CONSTANCIADELACLAVEUNICA", "TELCURP", "CURPCERTIFICADA",
                "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO",
                "CARTACOMPROMISO", "SOLICITUDDEINGRESO",
            ))
            or evidencia_solicitud(texto)[0]
            or es_carta_compromiso(texto)):
        return None

    # 1. Formatos específicos (RRA, Acta, Expediente Técnico, Oficios)
    if (contiene_tolerante(comp, "RECIBODEENTREGADEAYUDASOCIAL", 3)
            or contiene_tolerante(comp, "RECIBOAMIENTERASATISFACCIONLAAPORTACION", 4)):
        return "RECIBO_AYUDA_SOCIAL"
    if (contiene_tolerante(comp, "REPORTEDEAVANCEFISICOFINANCIERO", 3)
            or (contiene_tolerante(comp, "INDICADORESFINANCIEROS", 2)
                and any(contiene_tolerante(comp, k, 2) for k in ("MONTOMINISTRADO", "PORCENTAJEDEAVANCE", "CONDICIONPREVIA")))):
        return "REPORTE_AVANCE"
    if (contiene_tolerante(comp, "ACTADECONCLUSION", 2)
            and (contiene_tolerante(comp, "HASIDOCONCLUIDOENSUTOTALIDAD", 4)
                 or contiene_tolerante(comp, "REPORTEFOTOGRAFICODELASETAPASDELPROYECTO", 4)
                 or contiene_tolerante(comp, "EJECUCIONDELPROYECTOCOMUNITARIO", 3))):
        return "ACTA_CONCLUSION"
    tipo_tecnico = detectar_formato_tecnico_2026(texto, numero_pagina)
    if tipo_tecnico is not None:
        return tipo_tecnico
    if es_lista_asistencia(texto):
        return "LISTA_ASISTENCIA"
    if es_formato_observaciones(texto):
        return "FORMATO_OBSERVACIONES"
    if es_reporte_fotografico(texto, numero_pagina):
        return "EVIDENCIA_FOTOGRAFICA"
    if es_acta_asamblea(texto) or es_hoja_interior_acta_cobi(texto):
        return "ACTA_CONFORMACION"
    if es_caratula(texto):
        return "CARATULA_PROYECTO"
    if contiene_tolerante(comp, "VALIDACIONDEPROYECTO", 2) and contiene_tolerante(comp, "CGDCTSDCAD", 2):
        return "VALIDACION_PROYECTO"
    if contiene_tolerante(comp, "APROBACIONDEPROYECTO", 2) and contiene_tolerante(comp, "SEAPRUEBAELPROYECTOSOLICITADO", 3):
        return "OFICIO_APROBACION"
    if (contiene_tolerante(comp, "MEMORANDUMNO", 2)
            and any(contiene_tolerante(comp, k, 3) for k in (
                "SOLICITUDDESUFICIENCIAPRESUPUESTAL", "LIBERACIONDERECURSOS", "ORDENDEPAGOENVENTANILLA"))):
        return "OFICIO_MEMORANDUM"
    if ((contiene_tolerante(comp, "PRESUPUESTODETALLADO", 2) or contiene_tolerante(comp, "PRESUPUESTODEPROYECTO", 2))
            and any(contiene_tolerante(comp, k, 2) for k in ("CONCEPTOSDETRABAJO", "PRECIOSCOSTODIRECTO", "UNIDADDEMEDIDA"))):
        return "PRESUPUESTO_DETALLADO"
    if (contiene_tolerante(comp, "NUMEROSGENERADORES", 2)
            or (contiene_tolerante(comp, "PZASFACTOR", 1) and ("LARGO" in comp or "ANCHO" in comp))):
        return "NUMEROS_GENERADORES"
    if any(contiene_tolerante(comp, t, 2) for t in (
        "CROQUISDELPROYECTO", "CROQUISDEMACROLOCALIZACION",
        "MACROLOCALIZACIONDELPROYECTO", "MICROLOCALIZACIONDELPROYECTO"
    )):
        return "CROQUIS_PROYECTO"
    if contiene_tolerante(comp, "CALENDARIODEEJECUCIONDELPROYECTO", 3) or contiene_tolerante(comp, "CALENDARIODEEJECUCIONDEOBRA", 3):
        return "CALENDARIO_EJECUCION"

    # 2. Anclas institucionales globales del expediente del programa
    tiene_folio_programa = bool(re.search(r"SB(?:26)?CGDP[A-Z0-9]{2,6}[A-Z]{2}\d{3,5}", comp))
    tiene_leyenda_publica = contiene_tolerante(comp, "ESTEPROGRAMAESPUBLICOAJENOACUALQUIERPARTIDOPOLITICO", 5)
    tiene_sede_bienestar = (("20ORIENTE" in comp and ("2036" in comp or "2936" in comp or "HUMBOLDT" in comp or "72370" in comp))
                            or ("HUMBOLDT" in comp and "72370" in comp))
    tiene_cabecera_programa = (
        contiene_tolerante(comp, "PROGRAMADEOBRACOMUNITARIA", 3)
        and contiene_tolerante(comp, "PORAMORAPUEBLA", 2)
    )

    if es_expediente_tecnico_2026(texto):
        return "EXPEDIENTE_TECNICO"
    if tiene_folio_programa or tiene_leyenda_publica or tiene_sede_bienestar or tiene_cabecera_programa:
        return "FORMATO_PROGRAMA"

    return None


def es_constancia_sat(texto):
    """Identifica una Constancia de Situación Fiscal sin confundir menciones aisladas al SAT."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if not comp:
        return False

    titulo = any(contiene_tolerante(comp, marca, 3) for marca in (
        "CONSTANCIA DE SITUACION FISCAL",
        "CONSTANCIA DE SITUACIÓN FISCAL",
        "CEDULA DE IDENTIFICACION FISCAL",
        "CEDULA DE IDENTIFICACIÓN FISCAL",
    ))
    menciona_sat = any(contiene_tolerante(comp, marca, 3) for marca in (
        "SERVICIO DE ADMINISTRACION TRIBUTARIA",
        "SERVICIO DE ADMINISTRACIÓN TRIBUTARIA",
        "SAT",
    ))
    tiene_rfc = bool(re.search(r"(?<![A-Z0-9])RFC(?![A-Z0-9])", comp))
    anclas_fiscales = sum(1 for marca in (
        "REGIMEN FISCAL", "REGIMENES FISCALES",
        "LUGAR Y FECHA DE EMISION", "LUGAR Y FECHA DE EMISIÓN",
        "CODIGO POSTAL", "CODIGO POSTAL DEL DOMICILIO FISCAL",
        "ACTIVIDAD ECONOMICA", "ACTIVIDADES ECONOMICAS",
        "OBLIGACIONES FISCALES", "DOMICILIO FISCAL",
        "CEDULA DE IDENTIFICACION FISCAL",
    ) if contiene_tolerante(comp, marca, 3))

    # El título fiscal es la señal principal; las anclas corroboran OCR parcial.
    if titulo and (tiene_rfc or menciona_sat or anclas_fiscales >= 2):
        return True
    # Respaldo cuando el título quedó ilegible: exige SAT + RFC + varias anclas fiscales.
    return bool(menciona_sat and tiene_rfc and anclas_fiscales >= 3)


def _evidencia_cfe_independiente(texto):
    """Reconoce un recibo CFE por emisor y datos propios de facturación."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    emisor = (
        contiene_palabra(texto, "CFE")
        or contiene_tolerante(comp, "COMISIONFEDERALDEELECTRICIDAD", 5)
        or contiene_tolerante(comp, "SUMINISTRADORDESERVICIOSBASICOS", 5)
    )
    if not emisor:
        return False
    pistas = sum(bool(re.search(p, comp)) for p in (
        r"(?:N[O0]DESERVICIO|NUMERODESERVICIO|SERVICIO)[A-Z0-9]{5,}",
        r"(?:N[O0]DEMEDIDOR|NUMERODEMEDIDOR|RMU|RPU|TARIFA)",
        r"(?:KWH|ENERGIA|LECTURAANTERIOR|LECTURAACTUAL|CONSUMO)",
        r"(?:TOTALAPAGAR|LIMITEDEPAGO|FECHALIMITE|CORTEAPARTIR|PERIODOFACTURADO)",
    ))
    return pistas >= 2


def _tiene_estructura_recibo(texto):
    """Evita confundir un documento civil con un recibo por menciones aisladas."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if any(m in comp for m in (
        "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO", "REGISTROCIVIL",
        "IDENTIFICADORELECTRONICO", "DATOSDEFILIACION",
    )):
        return False
    anclas = sum(1 for m in (
        "TOTALAPAGAR", "FECHADEPAGO", "FOLIODEPAGO", "REFERENCIADEPAGO",
        "LINEADECAPTURA", "IMPORTE", "PAGADO", "RECIBODEPAGO",
    ) if contiene_tolerante(comp, m, 2))
    return anclas >= 3


def _es_constancia_domicilio_municipal_base(texto):
    """Evidencia municipal sin aplicar vetos que puedan consultar CURP."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if detectar_documento_programa_2026(texto) is not None or es_hoja_interior_acta_cobi(texto):
        return False
    autoridad = any(contiene_tolerante(comp, m, 2) for m in (
        "AYUNTAMIENTO", "PRESIDENCIAMUNICIPAL", "SECRETARIADELAYUNTAMIENTO",
        "JUEZDEPAZ", "PRESIDENCIAAUXILIAR", "DELEGACIONMUNICIPAL", "MUNICIPIODE",
    ))
    asunto = any(contiene_tolerante(comp, m, 2) for m in (
        "CONSTANCIADEDOMICILIO", "CONSTANCIADEVECINDAD", "CONSTANCIADERESIDENCIA",
        "ASUNTOCONSTANCIADEDOMICILIO", "ASUNTOCONSTANCIADEVECINDAD",
    ))
    cuerpo = (
        (contiene_tolerante(comp, "HACERCONSTAR", 2) or contiene_tolerante(comp, "HAGOCONSTAR", 2))
        and any(contiene_tolerante(comp, m, 2) for m in (
            "CONDOMICILIOEN", "TIENESUDOMICILIO", "TENIDOSUDOMICILIO",
            "RADICADOEN", "RESIDEEN", "AVECINDAD", "VENIDOHABITANDO",
        ))
    )
    return autoridad and (asunto or cuerpo)


def es_constancia_domicilio_municipal(texto):
    return _es_constancia_domicilio_municipal_base(texto)


def _es_recibo_predial_base(texto):
    """Detecta evidencia propia de una boleta o declaración predial."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    titulo = any(contiene_tolerante(comp, m, 3) for m in (
        "IMPUESTOPREDIAL", "DECLARACIONDEPAGODELIMPUESTOPREDIAL",
        "BOLETAPREDIAL", "RECIBODEPAGOPREDIAL", "PAGODELIMPUESTOPREDIAL",
    ))
    if not titulo:
        return False
    campos = sum(1 for m in (
        "BASEGRAVABLE", "FOLIODEPAGO", "OFICINARECAUDADORA",
        "UBICACIONDELINMUEBLE", "SUPERFICIEM2", "NODEPREDIO",
        "NODECUENTA", "EJERCICIOFISCAL", "DOMICILIOPARANOTIFICAR",
        "CONTRIBUYENTE", "LOCALIDADDELINMUEBLE",
    ) if contiene_tolerante(comp, m, 2))
    return campos >= 2


def es_recibo_predial(texto):
    return _es_recibo_predial_base(texto)


TERMINOS_CURP = [
    ("RENAPO", 1), ("GOBERNACION", 2), ("GRATUITO", 1),
    ("TELCURP", 1), ("POBLACION", 1), ("ESTADOSUNIDOSMEXICANOS", 3),
    ("ENTIDADDEREGISTRO", 2), ("CLAVEUNICA", 1),
    ("BASEDEDATOSNACIONAL", 2), ("IDENTIDAD", 1),
    ("CURPCERTIFICADA", 2), ("DERECHOALAIDENTIDAD", 2),
    ("ROSAICELARODRIGUEZ", 2), ("ABRAHAMGONZALEZ", 2),
]

PATRON_CURP = re.compile(r"[A-Z]{4}[0-9OIL]{6}[HM][A-Z]{2}[A-Z]{3}[A-Z0-9][0-9OIL]")
PATRON_FOLIO_CURP_15 = re.compile(r"(?<!\d)1\d{14}(?!\d)")


def _es_exclusivo_otro_documento(texto):
    if not texto:
        return True
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if tiene_mrz(comp) or any(m in comp for m in (
        "CREDENCIALPARAVOTAR", "INSTITUTONACIONALELECTORAL",
        "INSTITUTOFEDERALELECTORAL", "CLAVEDEELECTOR",
    )):
        return True
    if any(m in comp for m in (
        "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO",
        "IDENTIFICADORELECTRONICO", "DATOSDEFILIACION",
        "ANOTACIONESMARGINALES", "CERTIFICACIONENEXTRACTO",
        "COPIACERTIFICADADELACTA", "JUEZDELREGISTROCIVIL",
        "OFICIALDELREGISTROCIVIL", "DIRECCIONGRALREGISTRODELESTADOCIVIL",
        "DIRECTORGENERALDELREGISTROCIVIL", "LIBRODENACIMIENTOS",
        "NUMERODECERTIFICADODENACIMIENTO", "DATOSDELAPERSONAREGISTRADA",
        "CONSTANCIADESITUACIONFISCAL",
    )):
        return True
    # Estas dos comprobaciones usan _veto_no_es_recibo(), que a su vez
    # consulta es_curp_exacto(). Aquí se llaman las variantes internas sin
    # veto para evitar el ciclo CURP -> exclusividad -> documento -> CURP.
    if (es_carta_compromiso(texto) or es_constancia_sat(texto)
            or _es_constancia_domicilio_municipal_base(texto)
            or _es_recibo_predial_base(texto)):
        return True
    if (es_acta_asamblea(texto) or es_hoja_interior_acta_cobi(texto)
            or es_caratula(texto) or es_lista_asistencia(texto)
            or es_reporte_fotografico(texto) or es_formato_observaciones(texto)):
        texto_n = _normalizar_texto_cached(texto)
        tiene_evidencia_curp = (
            bool(PATRON_CURP.search(comp))
            or contar_marcadores_unicos(texto_n, comp) >= 1
            or contiene_tolerante(comp, "CONSTANCIADELACLAVEUNICA", 3)
        )
        if not tiene_evidencia_curp:
            return True
    return False


def _es_ajeno_a_curp(texto):
    return _es_exclusivo_otro_documento(texto)


def pistas_curp(texto):
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    hits = sum(1 for p, e in TERMINOS_CURP if contiene_tolerante(comp, p, e))
    patron = bool(PATRON_CURP.search(comp))
    return hits, patron


def puntaje_curp_tolerante(texto):
    hits, patron = pistas_curp(texto)
    return hits + (1 if patron else 0)


def es_curp_exacto(texto):
    if not texto:
        return False
    texto_n = _normalizar_texto_cached(texto)
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    marcadores = contar_marcadores_unicos(texto_n, comp)

    if (contiene(texto, "CONSTANCIA DE LA CLAVE UNICA DE REGISTRO DE POBLACION")
            or contiene(texto, "CONSTANCIA DE LA CLAVE UNICA")
            or contiene_tolerante(comp, "CONSTANCIADELACLAVEUNICA", 2)
            or contiene_tolerante(
                comp, "CONSTANCIADELACLAVEUNICADEREGISTRODEPOBLACION", 5)):
        return True

    if (contiene(texto, "ROSA ICELA RODRIGUEZ VELAZQUEZ")
            and contiene(texto, "SECRETARIA DE GOBERNACION")):
        return True

    es_credencial_ine = (
        tiene_mrz(comp)
        or any(contiene_tolerante(comp, p, e) for p, e in MARCAS_INE_FUERTES)
    )
    if es_credencial_ine:
        return False

    if PATRON_CURP.search(comp) and PATRON_FOLIO_CURP_15.search(texto_n):
        return True

    if PATRON_CURP.search(comp) and marcadores >= 1:
        return True

    if _es_exclusivo_otro_documento(texto):
        return False

    score = sum([
        contiene(texto, "RENAPO"),
        contiene(texto, "SECRETARIA DE GOBERNACION"),
        contiene(texto, "TRAMITE GRATUITO"),
        contiene(texto, "CURP Certificada"),
        contiene(texto, "Base de Datos Nacional"),
        contiene(texto, "El derecho a la identidad esta consagrado"),
        contiene(texto, "TELCURP"),
        contiene(texto, "800 911 11 11"),
    ])
    return score >= 2


MARCAS_INE_FUERTES = [
    ("CREDENCIALPARAVOTAR", 4),
    ("INSTITUTONACIONALELECTORAL", 5),
    ("INSTITUTOFEDERALELECTORAL", 5),
    ("CLAVEDEELECTOR", 3),
]

MARCAS_INE_DEBILES = [
    "DOMICILIO", "FECHA DE NACIMIENTO", "SECCION", "VIGENCIA",
    "EMISION", "ANO DE REGISTRO", "SEXO", "ELECTOR",
]


def _es_cartilla_smn(comp):
    """Detecta la Cartilla de Identidad del Servicio Militar Nacional como identificación oficial."""
    tiene_sedena = (
        contiene_tolerante(comp, "SECRETARIADELADEFENSANACIONAL", 4)
        or contiene_tolerante(comp, "SERVICIOMILITARNACIONAL", 3)
        or contiene_tolerante(comp, "CARTILLADEIDENTIDAD", 3)
    )
    if tiene_sedena and (
        contiene_tolerante(comp, "CARTILLADEIDENTIDAD", 3)
        or contiene_tolerante(comp, "SERVICIOMILITARNACIONAL", 3)
        or contiene_tolerante(comp, "JUNTAMUNICIPALDERECLUTAMIENTO", 4)
        or contiene_tolerante(comp, "ZONAMILITAR", 2)
        or bool(re.search(r"MATRICULA[A-Z0-9]{5,10}", comp))
    ):
        return True
    return False


def tiene_mrz(comp):
    if re.search(r"IDMEX[0-9OIL]{5,}", comp):
        return True
    # Cubre errores OCR donde IDMEX se lee como 16MEX, 10MEX, I0MEX, etc.
    if re.search(r"(?:[I1L][D0]|[0-9OIL]{2})[A-Z0-9]{0,2}M[E3]X[0-9OIL]{5,}", comp):
        return True
    # Captura líneas MRZ de reverso INE con << y secuencias numéricas (ej. 42758295291<<0192082457927)
    if re.search(r"[0-9OIL]{8,14}<<[0-9OIL]{8,14}", comp):
        return True
    if re.search(r"<{4,}", comp):
        return True
    if re.search(r"M[E3]X<[0-9OIL]{2}", comp):
        return True
    if re.search(r"P<M[E3]X", comp):
        return True
    if re.search(r"[0-9OIL]{6}[0-9OIL][HM][0-9OIL]{6}[0-9OIL]M[E3]X", comp):
        return True
    # MRZ parcial en escaneos borrosos de reverso INE (ej. 810517AMS212312)
    if re.search(r"[0-9OIL]{6}[A-Z0-9][HM][0-9OIL]{6}", comp) and any(
        tok in comp for tok in ("MEX", "INE", "IFE", "ELECTOR", "INSTITUTO", "CREDENCIAL")
    ):
        return True
    return False


def marcas_ine_fuertes(texto):
    if es_cotizacion(texto):
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if tiene_mrz(comp):
        return True
    # Regla explícita: símbolo '<' junto con al menos un identificador fuerte de INE/Pasaporte
    if "<" in comp and (
        any(contiene_tolerante(comp, p, e) for p, e in MARCAS_INE_FUERTES)
        or any(contiene_tolerante(comp, h, 3) for h in (
            "INSTITUTONACIONAL", "NACIONALELECTORAL", "CREDENCIALPARA",
            "CREDENCIALAVOTAR", "PARAVOTAR", "IDMEX", "PASAPORTE",
            "SECRETARIADERELACIONESEXTERIORES",
        ))
    ):
        return True
    if _es_cartilla_smn(comp):
        return True
    if any(contiene_tolerante(comp, p, e) for p, e in MARCAS_INE_FUERTES):
        return True
    # La clave de elector (6 letras + 8 dígitos + H/M + 3 dígitos) solo vale como marca fuerte
    # si NO es una Constancia CURP ni Acta de Nacimiento y viene acompañada de campos de credencial.
    if (not es_curp_exacto(texto)
            and not any(m in comp for m in (
                "CONSTANCIADELACLAVEUNICA", "TELCURP", "RENAPO", "TRAMITEGRATUITO",
                "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO", "REGISTROCIVIL", "REGISTRODELESTADOCIVIL"
            ))
            and re.search(r"[A-Z]{6}[0-9OIL]{8}[HM][0-9OIL]{3}", comp)
            and cuenta_coincidencias(texto, MARCAS_INE_DEBILES) >= 1):
        return True
    # Rescate de INE borrosa con encabezado parcial + segmento numérico tipo MRZ/clave
    if (any(contiene_tolerante(comp, h, 3) for h in (
            "INSTITUTONACIONAL", "NACIONALELECTORAL", "CREDENCIALPARA", "CREDENCIALAVOTAR", "PARAVOTAR"))
            and (re.search(r"[0-9OIL]{6}[A-Z0-9]{1,3}[0-9OIL]{5,}", comp)
                 or cuenta_coincidencias(texto, MARCAS_INE_DEBILES) >= 1)):
        return True
    return False


def _decodificar_qr_superior_curp(pagina):
    if pagina is None or not (_TIENE_CV2 or _TIENE_PYZBAR):
        return ""
    try:
        r = pagina.rect
        clip = fitz.Rect(r.width * 0.68, r.height * 0.10, r.width * 0.97, r.height * 0.38)
        pix = pagina.get_pixmap(dpi=350, clip=clip, colorspace=fitz.csGRAY, alpha=False)
        img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    except Exception:
        return ""

    candidatos = [img]
    if _TIENE_CV2:
        try:
            arr = _np.asarray(img, dtype=_np.uint8)
            clahe = _cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(arr)
            _, otsu = _cv2.threshold(clahe, 0, 255, _cv2.THRESH_BINARY + _cv2.THRESH_OTSU)
            candidatos.extend([Image.fromarray(clahe), Image.fromarray(otsu)])
        except Exception:
            pass

    dato_encontrado = ""
    for v in candidatos:
        if _TIENE_PYZBAR:
            try:
                sym_qr = [ZBarSymbol.QRCODE] if getattr(ZBarSymbol, "QRCODE", None) else None
                dec = _decode_barcodes(v, symbols=sym_qr) if sym_qr else _decode_barcodes(v)
                for item in dec:
                    txt = item.data.decode("utf-8", errors="ignore").strip()
                    if txt:
                        dato_encontrado = txt
                        break
            except Exception:
                pass
        if not dato_encontrado and _TIENE_CV2:
            try:
                val, _, _ = _cv2.QRCodeDetector().detectAndDecode(_np.asarray(v, dtype=_np.uint8))
                if val:
                    dato_encontrado = val.strip()
            except Exception:
                pass
        if dato_encontrado:
            break

    for v in candidatos:
        try:
            v.close()
        except Exception:
            pass
    return dato_encontrado


def _decodificar_codigos_ine(pagina):
    if pagina is None or not (_TIENE_CV2 or _TIENE_PYZBAR):
        return [], []
    qrs = []
    barras = []
    try:
        pix = pagina.get_pixmap(dpi=280, colorspace=fitz.csGRAY, alpha=False)
        img_gris = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    except Exception:
        return [], []

    def _generar_variantes_cv2():
        out = [img_gris]
        if _TIENE_CV2:
            try:
                arr = _np.asarray(img_gris, dtype=_np.uint8)
                clahe = _cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(arr)
                bin_adapt = _cv2.adaptiveThreshold(
                    clahe, 255, _cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    _cv2.THRESH_BINARY, 31, 11
                )
                _, bin_otsu = _cv2.threshold(clahe, 0, 255, _cv2.THRESH_BINARY + _cv2.THRESH_OTSU)
                out.extend([
                    Image.fromarray(clahe),
                    Image.fromarray(bin_adapt),
                    Image.fromarray(bin_otsu),
                ])
            except Exception:
                pass
        return out

    variantes = None
    simbolos = [
        s for s in (
            getattr(ZBarSymbol, "QRCODE", None),
            getattr(ZBarSymbol, "CODE128", None),
            getattr(ZBarSymbol, "CODE39", None),
            getattr(ZBarSymbol, "PDF417", None),
            getattr(ZBarSymbol, "I25", None),
        ) if s is not None
    ] if _TIENE_PYZBAR else []

    def _intentar_pyzbar(img_v):
        if not _TIENE_PYZBAR:
            return
        try:
            decoded = _decode_barcodes(img_v, symbols=simbolos) if simbolos else _decode_barcodes(img_v)
        except Exception:
            decoded = []
        for r in decoded:
            try:
                dato = r.data.decode("utf-8", errors="ignore").strip()
                tipo_sym = str(r.type)
            except Exception:
                continue
            if not dato:
                continue
            if tipo_sym == "QRCODE":
                if dato not in qrs:
                    qrs.append(dato)
            else:
                par = ("barras", dato)
                if par not in barras:
                    barras.append(par)

    def _intentar_cv2_qr(img_v):
        if not _TIENE_CV2:
            return
        try:
            detector = _cv2.QRCodeDetector()
            arr_v = _np.asarray(img_v, dtype=_np.uint8)
            ok, infos, _, _ = detector.detectAndDecodeMulti(arr_v)
            if ok and infos:
                for info in infos:
                    if info and info not in qrs:
                        qrs.append(info)
            if not qrs:
                val, _, _ = detector.detectAndDecode(arr_v)
                if val and val not in qrs:
                    qrs.append(val)
        except Exception:
            pass

    _intentar_pyzbar(img_gris)
    if not qrs:
        _intentar_cv2_qr(img_gris)

    if not qrs and not barras and _TIENE_CV2:
        variantes = _generar_variantes_cv2()
        for v in variantes[1:]:
            if _TIENE_PYZBAR:
                _intentar_pyzbar(v)
            if not qrs:
                _intentar_cv2_qr(v)
            if qrs or barras:
                break

    if variantes:
        for v in variantes:
            try:
                v.close()
            except Exception:
                pass
    else:
        try:
            img_gris.close()
        except Exception:
            pass
    return qrs, barras


def _es_codigo_curp_o_ine_valido(qrs, barras, texto_norm=""):
    for dato in qrs:
        d = dato.strip()
        if not d:
            continue
        up = d.upper()
        if "INE.MX" not in up and "LISTANOMINAL" not in up:
            if _CODIGO_CURP.search(up) or ("|" in d and len(d.split("|")) >= 5):
                return "CURP", "auxiliar QR CURP"

    for _, dato in barras:
        d = dato.strip()
        comp_d = _PATRON_COMPACTO.sub("", d.upper())
        if PATRON_FOLIO_CURP_15.fullmatch(comp_d) and "INSTITUTO NACIONAL ELECTORAL" not in texto_norm and "IDMEX" not in texto_norm:
            return "CURP", "auxiliar código lineal CURP"

    for dato in qrs:
        d = dato.strip()
        if not d:
            continue
        low = d.lower()
        if "ine.mx" in low or "listanominal" in low:
            return "INE", "auxiliar QR INE"
        comp_d = _PATRON_COMPACTO.sub("", d.upper())
        if re.search(r"IDMEX[0-9]{6,}", comp_d):
            return "INE", "auxiliar QR IDMEX"
        if re.fullmatch(r"[0-9]{9,13}", comp_d):
            return "INE", "auxiliar QR CIC/OCR INE"

    for _, dato in barras:
        d = dato.strip()
        comp_d = _PATRON_COMPACTO.sub("", d.upper())
        if re.fullmatch(r"[0-9]{12,15}", comp_d):
            if not any(m in texto_norm for m in (
                "ACTA DE NACIMIENTO", "EXTRACTO DE NACIMIENTO", "REGISTRO CIVIL",
                "REGISTRO DEL ESTADO CIVIL", "CERTIFICACION EN EXTRACTO",
                "IDENTIFICADOR ELECTRONICO", "CRIP", "JUEZ DEL REGISTRO",
            )):
                return "INE", "auxiliar código lineal INE"

    return None, ""


def detectar_bloques_qr_ine(pagina):
    if not _TIENE_CV2:
        return False
    try:
        pix = pagina.get_pixmap(matrix=fitz.Matrix(0.75, 0.75),
                                colorspace=fitz.csGRAY, alpha=False)
        g = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        arr = _np.array(g, dtype=_np.uint8)
        try:
            detector = _cv2.QRCodeDetector()
            ok, pts = detector.detectMulti(arr)
            if ok and pts is not None and len(pts) >= 1:
                return True
        except Exception:
            pass
        binaria = _cv2.adaptiveThreshold(
            arr, 1,
            _cv2.ADAPTIVE_THRESH_MEAN_C,
            _cv2.THRESH_BINARY_INV,
            25, 10
        ).astype(_np.float32)
        dens_global = float(binaria.mean())
        if dens_global > QR_DENS_GLOBAL_MAX:
            return False
        k = 30
        kernel = _np.ones((k, k), dtype=_np.float32) / (k * k)
        dens_local = _cv2.filter2D(binaria, -1, kernel)
        zonas = (dens_local > QR_DENSIDAD_MIN).astype(_np.uint8)
        frac = float(zonas.mean())
        return QR_FRACCION_MIN <= frac <= QR_FRACCION_MAX
    except Exception:
        return False


def _tiene_pistas_curp_o_gob(texto):
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if PATRON_CURP.search(comp):
        return True
    hits, _ = pistas_curp(texto)
    if hits >= 1:
        return True
    return any(m in comp for m in (
        "ESTADOSUNIDOSMEXICANOS", "ENTIDADDEREGISTRO", "ROSAICELA",
        "GOBERNACION", "TRAMITEGRATUITO", "TELCURP", "RENAPO", "ARCOP"
    ))


def _tiene_indicios_recibo_o_ajeno_ine(texto):
    if not texto:
        return False
    if es_cotizacion(texto):
        return True
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if (es_recibo_cfe(texto) or es_recibo_telmex(texto)
            or es_recibo_telefono_generico(texto) or es_constancia_sat(texto)
            or es_constancia_domicilio_municipal(texto) or es_recibo_predial(texto)
            or es_hoja_interior_acta_cobi(texto) or es_expediente_tecnico_2026(texto)
            or detectar_documento_programa_2026(texto) is not None
            or clasificar_comprobante(texto) != ""):
        return True
    return any(m in comp for m in (
        "CFE", "COMISIONFEDERAL", "SUMINISTRADOR", "SERVICIOSBASICOS",
        "NODESERVICIO", "NUMERODESERVICIO", "NODEMEDIDOR", "CORTAAPARTIR",
        "CORTEAPARTIR", "LIMITEDEPAGO", "FECHALIMITE", "TOTALAPAGAR",
        "PERIODOFACTURADO", "CONSUMORESPONSABLE", "KWH", "TARIFA",
        "TELMEX", "TELEFONOSDEMEXICO", "TOTALPLAY", "IZZI", "MEGACABLE",
        "CONSTANCIADESITUACIONFISCAL", "SERVICIODEADMINISTRACIONTRIBUTARIA",
        "IMPUESTOPREDIAL", "BASEGRAVABLE", "OFICINARECAUDADORA",
        "CONSTANCIADEDOMICILIO", "CONSTANCIADEVECINDAD", "SECRETARIADELAYUNTAMIENTO",
        "NUMEROSGENERADORES", "PZASFACTOR", "PORAMORAPUEBLA", "OBRACOMUNITARIA",
        "COMITEPARAELBIENESTAR", "ESTEPROGRAMAESPUBLICOAJENO",
    ))


def es_ine_pagina_o_texto(texto, pagina=None, usar_auxiliar_codigos=False, permitir_heuristica_qr=False):
    if es_cotizacion(texto):
        return False, ""
    if es_curp_exacto(texto) or es_acta_nacimiento(texto):
        return False, ""
    es_parr, cant_p, _ = detectar_curp_por_parrafos(texto)
    if es_parr and cant_p >= 1:
        return False, ""
    if (detectar_exclusion_encabezado(texto)
            or es_hoja_interior_acta_cobi(texto)
            or detectar_documento_programa_2026(texto) is not None
            or _es_presupuesto_estructural(texto)
            or _evidencia_cfe_independiente(texto)):
        return False, ""

    if marcas_ine_fuertes(texto):
        return True, f"caras: {caras_ine(texto)}"

    if _tiene_indicios_recibo_o_ajeno_ine(texto):
        return False, ""

    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    if contiene_tolerante(comp, "CREDENCIALPARAVOTAR", 4):
        return True, f"caras: {caras_ine(texto)}"
    if contiene_tolerante(comp, "INSTITUTONACIONALELECTORAL", 5):
        return True, f"caras: {caras_ine(texto)}"
    if contiene_tolerante(comp, "CLAVEDEELECTOR", 3):
        return True, f"caras: {caras_ine(texto)}"
    if cuenta_coincidencias(texto, MARCAS_INE_DEBILES) >= 3:
        return True, f"caras: {caras_ine(texto)}"

    if usar_auxiliar_codigos and pagina is not None:
        qrs, barras = _decodificar_codigos_ine(pagina)
        tipo_cod, desc_cod = _es_codigo_curp_o_ine_valido(qrs, barras, _normalizar_texto_cached(texto))
        if tipo_cod == "INE":
            if desc_cod != "auxiliar código lineal INE" or (
                not _tiene_indicios_recibo_o_ajeno_ine(texto)
                and not es_caratula(texto)
                and not es_acta_asamblea(texto)
                and not es_lista_asistencia(texto)
                and not es_reporte_fotografico(texto)
                and not es_formato_observaciones(texto)
            ):
                return True, f"{desc_cod} detectado"

    if (permitir_heuristica_qr
            and pagina is not None
            and not _tiene_pistas_curp_o_gob(texto)
            and not _tiene_indicios_recibo_o_ajeno_ine(texto)
            and len(comp) < MAX_CHARS_TEXTO_CORTO
            and detectar_bloques_qr_ine(pagina)):
        if (cuenta_coincidencias(texto, MARCAS_INE_DEBILES) >= 2
                or any(tok in comp for tok in ("IDMEX", "CREDENCIAL", "ELECTORAL", "VOTAR", "CLAVEDEELECTOR"))):
            return True, "bloques QR INE + indicios"

    if re.search(r"M[E3]X<[0-9OIL]", comp):
        return True, f"caras: {caras_ine(texto)}"
    return False, ""


def es_ine_texto(texto, pagina=None):
    ok, _ = es_ine_pagina_o_texto(texto, pagina, usar_auxiliar_codigos=False)
    return ok


def caras_ine(texto):
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    frente = any(contiene_tolerante(comp, p, e) for p, e in [
        ("CREDENCIALPARAVOTAR", 3), ("CLAVEDEELECTOR", 3),
        ("FECHADENACIMIENTO", 2), ("DOMICILIO", 1)])
    reverso = tiene_mrz(comp)
    if frente and reverso:
        return "frente+reverso"
    if frente:
        return "frente"
    if reverso:
        return "reverso"
    return "?"


def es_curp(texto, pagina=None):
    if es_curp_exacto(texto):
        return True
    if _es_ajeno_a_curp(texto):
        return False
    if es_ine_texto(texto, pagina):
        return False
    hits, patron = pistas_curp(texto)
    if patron and hits >= 2:
        return True
    if hits >= MIN_PUNTAJE_CURP_TOLERANTE:
        return True
    return False


# ============================================================
# Lectura compartida de QR y códigos de barras
# ============================================================

_CODIGO_CURP = re.compile(r"[A-Z]{4}[0-9]{6}[HM][A-Z]{5}[A-Z0-9][0-9]")


def indicios_codificados(qrs, barras):
    indicios = set()
    for origen, contenido in [("QR", t) for t in qrs] + barras:
        dato = (contenido or "").strip()
        if not dato:
            continue
        # Los QR de Registro Civil pueden contener saltos de línea, nombres y campos.
        compacto_dato = re.sub(r"\s+", "", dato).upper()
        url_candidata = re.search(r"https?://[^\s|]+|(?:WWW\.)?[A-Z0-9.-]+\.[A-Z]{2,}/[^\s|]*", dato, re.I)
        try:
            url_texto = url_candidata.group(0) if url_candidata else dato
            url = urlsplit(url_texto if "://" in url_texto else "//" + url_texto)
            host = (url.hostname or "").lower()
            ruta = (url.path or "").lower()
        except ValueError:
            host, ruta = "", ""
        if host == "ine.mx" or host.endswith(".ine.mx") or "INE.MX/" in compacto_dato:
            indicios.add(("INE", origen))
        if (host == "registrocivil.gob.mx" or host.endswith(".registrocivil.gob.mx")
                or "CEVAR.REGISTROCIVIL" in compacto_dato
                or ("GOB.MX" in compacto_dato and "ACTANACIMIENTO" in compacto_dato)
                or "REGISTROCIVIL.GOB.MX" in compacto_dato):
            indicios.add(("ACTA", origen))
        if host in {"consultacurp.segob.gob.mx", "renapo.segob.gob.mx"} or (
            host in {"gob.mx", "www.gob.mx"} and ruta.startswith("/curp/")
        ):
            indicios.add(("CURP", origen))
        upper_dato = compacto_dato
        if _CODIGO_CURP.fullmatch(upper_dato) or _CODIGO_CURP.search(upper_dato):
            if "INE.MX" not in upper_dato and "REGISTROCIVIL" not in upper_dato:
                indicios.add(("CURP", origen))
        if origen == "barras" and PATRON_FOLIO_CURP_15.fullmatch(dato):
            indicios.add(("CURP", origen))
        if re.fullmatch(r"[0-9]{20,45}", compacto_dato):
            indicios.add(("CODIGO_NUMERICO_LARGO", origen))
    return frozenset(indicios)


_CACHE_CODIGOS = {}
_CACHE_CODIGOS_LOCK = threading.Lock()


def _leer_indicios_codificados(pagina):
    if pagina is None:
        return frozenset()

    qrs = []
    barras = []
    imagenes_auxiliares = []

    if _TIENE_CV2 or _TIENE_PYZBAR:
        img_gris = None
        try:
            # QR densos y códigos pequeños de actas modernas requieren más resolución.
            pix = pagina.get_pixmap(dpi=300, colorspace=fitz.csGRAY, alpha=False)
            img_gris = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        except Exception:
            img_gris = None

        if img_gris is not None and _TIENE_CV2:
            try:
                arr = _np.asarray(img_gris)
                imagenes_auxiliares.append(arr)
                try:
                    _, otsu = _cv2.threshold(arr, 0, 255, _cv2.THRESH_BINARY + _cv2.THRESH_OTSU)
                    imagenes_auxiliares.append(otsu)
                except Exception:
                    pass

                # QR en posiciones habituales de actas SID. Se conservan también
                # la página completa y sus variantes para no depender de una plantilla.
                try:
                    rect = pagina.rect
                    regiones_qr = (
                        fitz.Rect(rect.width * .52, rect.height * .015,
                                  rect.width * .995, rect.height * .43),
                        fitz.Rect(rect.width * .005, rect.height * .54,
                                  rect.width * .49, rect.height * .995),
                    )
                    for region_qr in regiones_qr:
                        pix_roi = pagina.get_pixmap(
                            dpi=400, clip=region_qr,
                            colorspace=fitz.csGRAY, alpha=False
                        )
                        roi = _np.frombuffer(pix_roi.samples, dtype=_np.uint8).reshape(
                            pix_roi.height, pix_roi.width
                        )
                        ampliada = _cv2.resize(
                            roi, None, fx=2.0, fy=2.0,
                            interpolation=_cv2.INTER_CUBIC
                        )
                        imagenes_auxiliares.append(ampliada)
                        try:
                            adaptativa = _cv2.adaptiveThreshold(
                                ampliada, 255, _cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                _cv2.THRESH_BINARY, 31, 7
                            )
                            imagenes_auxiliares.append(adaptativa)
                        except Exception:
                            pass
                        try:
                            clahe = _cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                            realzada = clahe.apply(ampliada)
                            imagenes_auxiliares.append(realzada)
                        except Exception:
                            pass
                except Exception:
                    pass

                detector = _cv2.QRCodeDetector()
                for variante in imagenes_auxiliares:
                    try:
                        _, decoded_info, _, _ = detector.detectAndDecodeMulti(variante)
                        if decoded_info:
                            qrs.extend(info for info in decoded_info if info and info not in qrs)
                    except Exception:
                        pass
                    if not qrs:
                        try:
                            val, _, _ = detector.detectAndDecode(variante)
                            if val and val not in qrs:
                                qrs.append(val)
                        except Exception:
                            pass
            except Exception:
                pass

        if img_gris is not None and _TIENE_PYZBAR:
            try:
                simbolos = [
                    s for s in (
                        getattr(ZBarSymbol, "CODE128", None),
                        getattr(ZBarSymbol, "CODE39", None),
                        getattr(ZBarSymbol, "EAN13", None),
                        getattr(ZBarSymbol, "EAN8", None),
                        getattr(ZBarSymbol, "UPCA", None),
                        getattr(ZBarSymbol, "I25", None),
                        getattr(ZBarSymbol, "QRCODE", None),
                    ) if s is not None
                ]
                variantes_pil = [img_gris]
                for arr in imagenes_auxiliares[1:]:
                    try:
                        variantes_pil.append(Image.fromarray(arr))
                    except Exception:
                        pass
                vistos = set()
                for variante in variantes_pil:
                    try:
                        decoded = _decode_barcodes(variante, symbols=simbolos) if simbolos else _decode_barcodes(variante)
                    except Exception:
                        try:
                            decoded = _decode_barcodes(variante)
                        except Exception:
                            decoded = []
                    for r in decoded:
                        try:
                            dato = r.data.decode("utf-8", errors="ignore").strip()
                            tipo_sym = str(r.type)
                        except Exception:
                            continue
                        if dato and (tipo_sym, dato) not in vistos:
                            vistos.add((tipo_sym, dato))
                            if tipo_sym == "QRCODE":
                                qrs.append(dato)
                            else:
                                barras.append(("barras", dato))
                for variante in variantes_pil[1:]:
                    variante.close()
            except Exception:
                pass

        if img_gris is not None:
            img_gris.close()

    indicios = set(indicios_codificados(qrs, barras))
    # Un identificador lineal de 20 dígitos solo es de acta si la propia página
    # aporta contexto registral; nunca se etiqueta automáticamente como recibo.
    try:
        texto_pagina = pagina.get_text("text") or ""
    except Exception:
        texto_pagina = ""
    comp = _PATRON_COMPACTO.sub("", normalizar(texto_pagina))
    tiene_contexto_acta = bool(
        re.search(r"ACTADENACIMIENTO|IDENTIFICADORELECTRONICO|REGISTROCIVIL|ENTIDADDEREGISTRO", comp)
    )
    if tiene_contexto_acta and any(re.fullmatch(r"[0-9]{20,45}", re.sub(r"\s+", "", d))
                                   for _, d in barras):
        indicios.add(("ACTA", "barras"))
    return frozenset(indicios)


def codigos_pagina(pagina):
    if pagina is None:
        return frozenset()
    try:
        documento = pagina.parent
        key = (documento.name or id(documento), pagina.xref)
    except Exception:
        return _leer_indicios_codificados(pagina)
    with _CACHE_CODIGOS_LOCK:
        if key in _CACHE_CODIGOS:
            return _CACHE_CODIGOS[key]
    resultado = _leer_indicios_codificados(pagina)
    with _CACHE_CODIGOS_LOCK:
        _CACHE_CODIGOS[key] = resultado
    return resultado


# ============================================================
# ACTAS DE NACIMIENTO Y RECIBOS
# ============================================================

def _es_documento_ajeno_a_acta(texto):
    """Veto conservador de documentos ajenos; no descarta una CURP impresa dentro de un acta."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    cab = _PATRON_COMPACTO.sub("", normalizar(" ".join(texto.splitlines()[:24])))
    if not comp:
        return False
    if (es_cedula_profesional(texto) or es_cotizacion(texto)
            or es_constancia_sat(texto)
            or es_carta_compromiso(texto) or es_acta_asamblea(texto)
            or es_hoja_interior_acta_cobi(texto) or es_lista_asistencia(texto)
            or es_formato_observaciones(texto) or es_reporte_fotografico(texto)
            or es_caratula(texto)):
        return True
    if (marcas_ine_fuertes(texto)
            or contiene_tolerante(comp, "CREDENCIALPARAVOTAR", 4)
            or contiene_tolerante(comp, "INSTITUTONACIONALELECTORAL", 5)
            or contiene_tolerante(comp, "CLAVEDEELECTOR", 3)
            or ("IDMEX" in comp and any(k in comp for k in ("ELECTOR", "VOTAR", "INE.MX")))):
        return True
    # Las actas actuales pueden imprimir CURP: solo vetar una constancia CURP inequívoca.
    # Una CURP impresa dentro de un acta moderna no debe vetar el acta.
    # Solo se considera ajena cuando es una constancia CURP independiente,
    # o cuando no existen señales registrales propias de un acta de nacimiento.
    marcas_registro_acta = any(m in comp for m in (
        "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO", "PARTIDADENACIMIENTO",
        "REGISTROCIVIL", "REGISTRODELESTADOCIVIL", "OFICIALIA",
        "IDENTIFICADORELECTRONICO", "DATOSDEFILIACION", "DATOSDELAPERSONAREGISTRADA",
        "ANOTACIONESMARGINALES", "CERTIFICACIONENEXTRACTO", "COPIACERTIFICADADELACTA",
        "JUEZDELREGISTROCIVIL", "LIBRODENACIMIENTOS", "CODIGODEVERIFICACION",
        "FOJA", "PARTIDANUMERO",
    ))
    es_constancia_curp = (
        "CONSTANCIADELACLAVEUNICA" in comp
        or ("TELCURP" in comp and ("RENAPO" in comp or "TRAMITEGRATUITO" in comp))
        or (es_curp_exacto(texto) and not marcas_registro_acta)
    )
    if es_constancia_curp:
        return True
    if es_constancia_sat(texto):
        return True
    if (clasificar_comprobante(texto) or _evidencia_cfe_independiente(texto)
            or _tiene_estructura_recibo(texto) or es_recibo_predial(texto)
            or es_constancia_domicilio_municipal(texto)):
        return True
    if re.search(
        r"ACTAD(?:E|EL)?(?:MATRIMONIO|DEFUNCION|DIVORCIO|RECONOCIMIENTO)|"
        r"CONSTANCIADE(?:VECINDAD|DOMICILIO|RESIDENCIA)", comp
    ):
        return True
    if (detectar_documento_programa_2026(texto) is not None
            or detectar_formato_tecnico_2026(texto) is not None
            or es_expediente_tecnico_2026(texto)):
        return True
    if ("REGISTRODEPOBLACION" in cab and "RENAPO" in comp
            and "TRAMITEGRATUITO" in comp):
        return True
    return False


def _anclas_historicas_acta(texto):
    """Reconoce actas de distintas épocas mediante autoridad, asiento y estructura registral."""
    if not texto:
        return False
    comp = _texto_compacto_cached(texto)[:MAX_CHARS_TOLERANTE]
    cab = _PATRON_COMPACTO.sub("", normalizar(" ".join(texto.splitlines()[:32])))
    if not comp:
        return False

    titulo = any(contiene_tolerante(cab, patron, errores) for patron, errores in (
        ("ACTADENACIMIENTO", 3),
        ("EXTRACTODENACIMIENTO", 3),
        ("CERTIFICACIONDENACIMIENTO", 3),
        ("COPIACERTIFICADADELACTA", 3),
        ("PARTIDADENACIMIENTO", 3),
    ))
    formula_oficial = any(contiene_tolerante(comp, patron, errores) for patron, errores in (
        ("ENNOMBREDELESTADOLIBREYSOBERANODE", 5),
        ("CERTIFICOQUEENELLIBRO", 4),
        ("EXISTEASENTADAELACTA", 4),
        ("DIRECCIONGENERALDELREGISTROCIVIL", 5),
        ("DIRECCIONDELREGISTRODELESTADOCIVIL", 5),
        ("OFICINADELESTADOCIVIL", 4),
    ))
    autoridad = bool(re.search(
        r"REGISTROCIVIL|OFICIAL[I1]A|JUZGADODELREGISTRO|"
        r"DIRECCION(?:GENERAL)?DELREGISTRO|PODEREJECUTIVODELESTADO",
        comp
    ))
    nacimiento = bool(re.search(
        r"NACIM|NACID[OA]|DIOALUZ|FUEPRESENTAD[OA]|"
        r"HIJ[OA](?:NATURAL|LEGITIM[OA])|PORNOMBRE|"
        r"ACTADENACIMIENTO|PARTIDADENACIMIENTO",
        comp
    ))
    asiento = bool(re.search(
        r"FOJA[S]?[A-Z0-9]{0,5}|LIBRO(?:NUMERO|NO)?[A-Z0-9]{1,6}|"
        r"PARTIDA(?:NUMERO|NO)?[A-Z0-9]{1,8}|ACTANUMERO[A-Z0-9]{1,8}",
        comp
    ))
    grupos = (
        bool(re.search(r"DATOSDELAPERSONAREGISTRADA|DATOSDELREGISTRADO", comp)),
        bool(re.search(r"DATOSDEFILIACION|DATOSDELOSPADRES|NOMBREDELPADRE|NOMBREDELAMADRE|PROGENITOR", comp)),
        bool(re.search(r"ABUELOSPATERNOS|ABUELOSMATERNOS", comp)),
        bool(re.search(r"TESTIGOSDELACTO|TESTIGOS", comp)),
        bool(re.search(r"FUEPRESENTAD[OA]|PRESENTAD[OA]ANTE", comp)),
        bool(re.search(r"ANOTACIONESMARGINALES|ANOTACIONES", comp)),
    )
    estructura = sum(grupos)

    if titulo and nacimiento:
        return True
    if formula_oficial and autoridad and nacimiento:
        return True
    if estructura >= 3 and autoridad and nacimiento:
        return True

    # Machote fiscal histórico poblano (VPC-009): combinación muy específica
    # de derechos del Registro Civil y referencias al Código Civil.
    formato_pago_historico = (
        "DERECHOSDELREGISTROCIVIL" in comp
        and "VPC009" in comp
        and "CODIGOCIVIL" in comp
        and bool(re.search(r"ARTICULOS?54Y59", comp))
    )
    if formato_pago_historico:
        return True

    identificador_antiguo = bool(re.search(
        r"CRIP|0[12][0-9]{6,7}|A[0-9]{2}[0-9]{6,7}|VPC009|"
        r"ARTICULOS?(?:848Y849|54Y59|31Y37)",
        comp
    ))
    if autoridad and nacimiento and asiento and (estructura >= 1 or identificador_antiguo):
        return True
    return False


def es_acta_nacimiento(texto):
    if not texto or _es_documento_ajeno_a_acta(texto):
        return False
    t_norm = _normalizar_texto_cached(texto)
    t_limpio = (t_norm
                .replace("А", "A").replace("С", "C").replace("Т", "T")
                .replace("О", "O").replace("Е", "E").replace("Р", "P")
                .replace("М", "M").replace("Н", "H").replace("К", "K")
                .replace("В", "B").replace("Х", "X"))
    comp = _PATRON_COMPACTO.sub("", t_limpio)
    cab = _PATRON_COMPACTO.sub("", normalizar(" ".join(texto.splitlines()[:24])))
    if _anclas_historicas_acta(texto):
        return True
    zona_titulo = cab[:2200] if cab else comp[:2200]
    titulos_acta = (
        "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO",
        "PARTIDADENACIMIENTO", "HOJAESPECIALPARACERTIFICACION",
        "CERTIFICACIONENEXTRACTO", "COPIACERTIFICADADELACTA",
        "2ACOPIADELACTA",
    )
    if any(t in zona_titulo for t in titulos_acta):
        return True
    for patron, errores in (
        ("ACTADENACIMIENTO", 2), ("EXTRACTODENACIMIENTO", 2),
        ("PARTIDADENACIMIENTO", 3), ("HOJAESPECIALPARACERTIFICACION", 3),
        ("CERTIFICACIONENEXTRACTO", 3), ("CERTIFICOQUEENELLIBRO", 3),
        ("EXISTEASENTADAELACTA", 3),
    ):
        if contiene_tolerante(zona_titulo, patron, errores):
            return True
    pistas = (
        "DATOS DE LA PERSONA REGISTRADA", "DATOS DEL REGISTRADO",
        "DATOS DE FILIACION", "DATOS DE LOS PADRES", "ANOTACIONES MARGINALES",
        "FIRMA ELECTRONICA AVANZADA", "REGISTRO CIVIL", "REGISTRO DEL ESTADO CIVIL",
        "JUZGADO DEL REGISTRO", "NUMERO DE CERTIFICADO DE NACIMIENTO",
        "IDENTIFICADOR ELECTRONICO", "PROGENITOR UNO", "AMBOS PROGENITORES",
        "FECHA DE REGISTRO", "MUNICIPIO DE REGISTRO", "ENTIDAD DE REGISTRO",
        "FECHA DE NACIMIENTO", "LUGAR DE NACIMIENTO", "HORA DE NACIMIENTO",
        "FUE PRESENTADO", "TESTIGOS DEL ACTO", "ABUELOS PATERNOS Y MATERNOS",
        "JUEZ DEL REGISTRO CIVIL", "LIBRO DE NACIMIENTOS", "FOLIO DE SISTEMA",
        "PRESENTE CERTIFICACION", "DIRECTOR GENERAL DEL REGISTRO CIVIL",
        "DIRECCION DEL REGISTRO DEL ESTADO CIVIL", "JUZGADO DEL REGISTRO DEL ESTADO CIVIL",
        "CODIGO VERIFICACION", "CODIGO DE VERIFICACION", "PARTIDA DE NACIMIENTO",
        "ASENTADA EL ACTA", "EXISTE ASENTADA EL ACTA", "DATOS DEL REGISTRADO",
        "DATOS DE LOS PADRES", "ABUELOS PATERNOS Y MATERNOS", "TESTIGOS DEL ACTO",
        "FUE PRESENTADO VIVO", "ARTICULOS 848 Y 849", "ARTICULOS 54 Y 59",
        "CODIGO CIVIL", "CRIP", "FOLIO DE SISTEMA", "HOJA ESPECIAL PARA CERTIFICACION",
    )
    hits = sum(1 for p in pistas if p in t_limpio)
    anclas_estructurales = (
        ("EXISTEASENTADAELACTA", 3), ("DATOSDELREGISTRADO", 2),
        ("DATOSDELOSPADRES", 2), ("ABUELOSPATERNOS", 2),
        ("TESTIGOSDELACTO", 2), ("FUEPRESENTADOVIVO", 3),
        ("ARTICULOS848Y849", 3), ("ARTICULOS54Y59", 3),
        ("CODIGOCIVIL", 2), ("CRIP", 1), ("FOLIODESISTEMA", 2),
        ("CERTIFICOQUEENELLIBRO", 3),
    )
    puntos_estructura = sum(
        1 for patron, errores in anclas_estructurales
        if contiene_tolerante(comp, patron, errores)
    )
    titulo_acta_difuso = any(contiene_tolerante(zona_titulo, patron, errores) for patron, errores in (
        ("ACTADENACIMIENTO", 3), ("EXTRACTODENACIMIENTO", 3),
        ("HOJAESPECIALPARACERTIFICACION", 3),
        ("CERTIFICOQUEENELLIBRO", 3), ("EXISTEASENTADAELACTA", 3),
    ))
    autoridad_historica = any(contiene_tolerante(comp, patron, 3) for patron in (
        "REGISTROCIVIL", "DIRECCIONDELREGISTRODELESTADOCIVIL",
        "JUZGADODELREGISTRODELESTADOCIVIL",
        "ESTADOLIBREYSOBERANODEPUEBLA", "COMOJUEZDELREGISTRO",
    ))
    hecho_historico = any(contiene_tolerante(comp, patron, 3) for patron in (
        "NACIMIENTO", "NACIDA", "NACIDO", "HIJANATURAL", "HIJONATURAL",
        "HIJALEGITIMA", "HIJOLEGITIMO", "FUEPRESENTADO", "ACTANUMERO",
    ))
    if puntos_estructura >= 2 and (titulo_acta_difuso or autoridad_historica) and hecho_historico:
        return True
    autoridad = any(p in t_limpio for p in (
        "REGISTRO CIVIL", "REGISTRO DEL ESTADO CIVIL", "OFICIALIA",
        "JUEZ DEL REGISTRO", "DIRECTOR GENERAL DEL REGISTRO CIVIL",
        "ENTIDAD DE REGISTRO", "MUNICIPIO DE REGISTRO",
    ))
    hecho = any(p in t_limpio for p in (
        "NACIMIENTO", "DIO A LUZ", "FUE PRESENTADO", "FUE PRESENTADA",
        "PONE POR NOMBRE", "PONEN POR NOMBRE", "HIJO NATURAL",
        "HIJA NATURAL", "HIJO LEGITIMO", "HIJA LEGITIMA",
    ))
    filiacion = any(p in t_limpio for p in (
        "DATOS DE FILIACION", "DATOS DE LOS PADRES", "NOMBRE DEL PADRE",
        "NOMBRE DE LA MADRE", "PROGENITOR", "ABUELOS PATERNOS",
        "HIJO NATURAL", "HIJA NATURAL", "HIJO LEGITIMO", "HIJA LEGITIMA",
    ))
    return (hits >= 3 and hecho and (autoridad or filiacion)) or (
        autoridad and filiacion and hecho
    )

# ============================================================
# CLASIFICADOR — Prioridad: 1° Texto -> 2° Auxiliares QR/Barras solo en duda
# ============================================================

def corroborar_codigos(texto, indicios):
    if not indicios or not texto:
        return None, ""
    t = _texto_compacto_cached(texto)
    candidatos = {}
    for familia, origen in sorted(indicios):
        tipo = None
        if familia == "INE" and not detectar_exclusion_encabezado(texto):
            tipo = "INE"
        elif familia == "CURP" and not _es_ajeno_a_curp(texto) and (
            "CONSTANCIADELACLAVEUNICA" in t
            or "CURPCERTIFICADA" in t
            or ("REGISTRODEPOBLACION" in t and any(
                m in t for m in ("TELCURP", "RENAPO", "TRAMITEGRATUITO", "GOBERNACION")))
        ):
            tipo = "CURP"
        elif familia == "ACTA" and evaluar_acta(texto, codigo_registro=True)[0] == "ACTA":
            tipo = "ACTA_NACIMIENTO"
        elif familia == "RECIBO":
            tipo = clasificar_comprobante(texto, referencia_codificada=True)
        if tipo:
            candidatos[tipo] = f"código corroborado ({origen})"
    if len(candidatos) == 1:
        return next(iter(candidatos.items()))
    return None, ""


def clasificar_pagina(texto, pagina=None):
    t = _normalizar_texto_cached(texto)

    if len(t) < 3:
        if pagina is None or analizar_contenido_visual(pagina) < UMBRAL_PIXELES_OSCUROS:
            return "VACIA", 0.0, False, "", True
        return None, 0.0, False, "", False

    # CFE y presupuesto se verifican antes de cualquier aceptación rápida de INE.
    # Estas reglas son locales a la decisión INE/CFE; no alteran otros detectores.
    if _evidencia_cfe_independiente(texto):
        return "RECIBO_CFE_TELMEX", 100.0, False, "", True

    numero_pagina = None
    try:
        if pagina is not None:
            numero_pagina = int(pagina.number) + 1
    except Exception:
        numero_pagina = None

    if es_curp_exacto(t):
        _, cant, marc = detectar_curp_por_parrafos(t)
        return "CURP", 100.0, False, f"curp({cant}p,{marc}m)", False

    es_parr, cant, marc = detectar_curp_por_parrafos(t)
    if es_parr:
        return "CURP", 100.0, False, f"curp({cant}p,{marc}m)", False

    if es_acta_nacimiento(t):
        return "ACTA_NACIMIENTO", 0.0, False, "acta de nacimiento", True

    tipo_tecnico = detectar_formato_tecnico_2026(texto, numero_pagina)
    if tipo_tecnico is not None:
        return tipo_tecnico, 100.0, False, "formato técnico identificado por anclas del Excel 2026", True

    if (not detectar_exclusion_encabezado(texto)
            and not _es_presupuesto_estructural(texto)
            and not _evidencia_cfe_independiente(texto)
            and marcas_ine_fuertes(t)):
        return "INE", 100.0, False, f"caras: {caras_ine(t)}", False

    if evidencia_solicitud(texto)[0]:
        return "SOLICITUD", 100.0, False, "petición de ingreso corroborada", False

    if es_constancia_domicilio_municipal(texto):
        return "RECIBO_DOMICILIO", 100.0, False, "constancia de domicilio municipal", False

    if es_recibo_predial(texto):
        return "RECIBO_PREDIAL", 100.0, False, "recibo de impuesto predial", False

    doc_programa = detectar_documento_programa_2026(texto, numero_pagina)
    if doc_programa is not None:
        return doc_programa, 0.0, False, "documento del programa", True

    if es_expediente_tecnico_2026(texto):
        return "EXPEDIENTE_TECNICO", 0.0, False, "expediente técnico 2026", True

    if es_acta_nacimiento(t):
        return "ACTA_NACIMIENTO", 0.0, False, "acta de nacimiento", True

    if (not _es_presupuesto_estructural(texto)
            and not _evidencia_cfe_independiente(texto)
            and marcas_ine_fuertes(t)):
        return "INE", 100.0, False, f"caras: {caras_ine(t)}", False

    if evaluar_acta(t)[0] == "ACTA":
        return "ACTA_NACIMIENTO", 0.0, False, "acta de nacimiento", True

    if es_curp(t, pagina):
        return "CURP", 80.0, False, "curp por pistas", False

    ok_ine_tol, desc_ine_tol = es_ine_pagina_o_texto(
        t, pagina, usar_auxiliar_codigos=False, permitir_heuristica_qr=False)
    if ok_ine_tol:
        return "INE", 100.0, False, desc_ine_tol, False

    if pagina is not None:
        if not _es_exclusivo_otro_documento(t):
            qr_curp = _decodificar_qr_superior_curp(pagina)
            if qr_curp:
                up_qr = qr_curp.upper()
                if "INE.MX" not in up_qr and "LISTANOMINAL" not in up_qr:
                    if _CODIGO_CURP.search(up_qr) or ("|" in qr_curp and len(qr_curp.split("|")) >= 5):
                        return "CURP", 100.0, False, "auxiliar QR superior CURP detectado", False

        tipo_cod, nota_cod = corroborar_codigos(texto, codigos_pagina(pagina))
        if tipo_cod:
            return tipo_cod, 100.0, False, nota_cod, tipo_cod in TIPOS_NO_EXTRAIBLES

        qrs_aux, barras_aux = _decodificar_codigos_ine(pagina)
        tipo_aux, desc_aux = _es_codigo_curp_o_ine_valido(qrs_aux, barras_aux, t)
        if tipo_aux == "CURP" and not _es_exclusivo_otro_documento(t):
            return "CURP", 100.0, False, f"{desc_aux} detectado", False
        if tipo_aux == "INE" and not detectar_exclusion_encabezado(texto):
            if desc_aux != "auxiliar código lineal INE" or (
                not _tiene_indicios_recibo_o_ajeno_ine(t)
                and not es_caratula(t)
                and not es_acta_asamblea(t)
                and not es_lista_asistencia(t)
                and not es_reporte_fotografico(t)
                and not es_formato_observaciones(t)
            ):
                return "INE", 100.0, False, f"{desc_aux} detectado", False

    return None, 0.0, False, "", False


# ============================================================
# Análisis de imagen
# ============================================================

def analizar_contenido_visual(pagina):
    try:
        pix = pagina.get_pixmap(matrix=fitz.Matrix(0.4, 0.4),
                                colorspace=fitz.csGRAY, alpha=False)
        samples = pix.samples
        if not samples:
            return 0.0
        if _TIENE_CV2:
            arr = _np.frombuffer(samples, dtype=_np.uint8)
            if arr.size == 0:
                return 0.0
            return float((arr < 180).mean())
        n_total = n_dark = 0
        for i in range(0, len(samples), 20):
            n_total += 1
            if samples[i] < 180:
                n_dark += 1
        return (n_dark / n_total) if n_total else 0.0
    except Exception:
        return 0.0


def _tramos(valores, umbral, largo_min):
    tramos = []
    ini = None
    for i, v in enumerate(valores):
        if v >= umbral and ini is None:
            ini = i
        elif v < umbral and ini is not None:
            if i - ini >= largo_min:
                tramos.append((ini, i))
            ini = None
    if ini is not None and len(valores) - ini >= largo_min:
        tramos.append((ini, len(valores)))
    return tramos


def _fondo_estimado(g):
    w, h = g.size
    f = max(4, w // 300)
    nw, nh = max(1, w // f), max(1, h // f)
    if _TIENE_CV2:
        try:
            arr = _np.asarray(g, dtype=_np.uint8)
            chica = _cv2.resize(arr, (nw, nh), interpolation=_cv2.INTER_LINEAR)
            kernel = _np.ones((5, 5), dtype=_np.uint8)
            chica = _cv2.dilate(chica, kernel)
            chica = _cv2.GaussianBlur(chica, (0, 0), 3)
            grande = _cv2.resize(chica, (w, h), interpolation=_cv2.INTER_LINEAR)
            return Image.fromarray(grande)
        except Exception:
            pass
    chica = g.resize((nw, nh), RES_BILINEAR)
    chica = chica.filter(ImageFilter.MaxFilter(5))
    chica = chica.filter(ImageFilter.GaussianBlur(3))
    return chica.resize((w, h), RES_BILINEAR)


def perfil_forma(pagina):
    vacio = {"ocup": 0.0, "cob": 0.0, "bandas": 0, "tipo": "COMPACTO"}
    try:
        ancho_pt = max(1.0, pagina.rect.width)
        esc = 500.0 / ancho_pt
        pix = pagina.get_pixmap(matrix=fitz.Matrix(esc, esc),
                                colorspace=fitz.csGRAY, alpha=False)
        g = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        if g.size[0] < 50 or g.size[1] < 50:
            return vacio
        dif = ImageChops.subtract(_fondo_estimado(g), g)
        tinta = dif.point(lambda v: 255 if v > UMBRAL_DIFERENCIA_TINTA else 0)
        w, h = tinta.size
        mx, my = int(w * 0.03), int(h * 0.03)
        tinta = tinta.crop((mx, my, w - mx, h - my))
        w, h = tinta.size
        filas = [v / 255.0 for v in _valores(tinta.resize((1, h), RES_BOX))]
        cols = [v / 255.0 for v in _valores(tinta.resize((w, 1), RES_BOX))]
        bf = _tramos(filas, 0.012, 2)
        bc = _tramos(cols, 0.012, 2)
        alto = (bf[-1][1] - bf[0][0]) / h if bf else 0.0
        ancho = (bc[-1][1] - bc[0][0]) / w if bc else 0.0
        cob = alto * ancho
        celdas = [v / 255.0 for v in _valores(tinta.resize((16, 20), RES_BOX))]
        ocup = sum(1 for v in celdas if v >= 0.03) / float(len(celdas))
        if ocup >= UMBRAL_DENSO_OCUPACION and cob >= UMBRAL_DENSO_COBERTURA:
            tipo = "DENSO"
        elif ocup <= UMBRAL_COMPACTO_OCUPACION:
            tipo = "COMPACTO"
        else:
            tipo = "INTERMEDIO"
        return {"ocup": ocup, "cob": cob, "bandas": len(bf), "tipo": tipo}
    except Exception:
        return vacio


def caja_contenido(gris):
    try:
        if gris.size[0] < 50 or gris.size[1] < 50:
            return None
        if _TIENE_CV2:
            arr = _np.array(gris)
            binaria = _cv2.adaptiveThreshold(
                arr, 255,
                _cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                _cv2.THRESH_BINARY_INV,
                41, 15
            )
            bin_img = Image.fromarray(binaria)
        else:
            dif = ImageChops.subtract(_fondo_estimado(gris), gris)
            bin_img = dif.point(
                lambda v: 255 if v > UMBRAL_DIFERENCIA_TINTA else 0)
        bbox = bin_img.getbbox()
        if bbox is None:
            return None
        w, h = bin_img.size
        x0, y0, x1, y1 = bbox
        m = int(min(w, h) * 0.02)
        return (max(0, x0 - m), max(0, y0 - m),
                min(w, x1 + m), min(h, y1 + m))
    except Exception:
        return None


VOCABULARIO = set("""
LOS LAS DEL QUE POR CON PARA UNA SUS ESTA ESTE ESTADO NOMBRE DOMICILIO
FECHA CLAVE DATOS NACIMIENTO REGISTRO PERSONA PERSONAS SERVICIOS DERECHO
IDENTIDAD POBLACION GOBIERNO MUNICIPIO LOCALIDAD CIUDAD MEXICO PUEBLA
FIRMA NUMERO TELEFONO PROYECTO COMITE ASAMBLEA CREDENCIAL VOTAR ELECTOR
ELECTORAL INSTITUTO NACIONAL SECCION VIGENCIA EMISION SEXO CURP RENAPO
GOBERNACION SECRETARIA TRAMITE GRATUITO PROTEGIDA SEGURA CADA TODOS DIAS
UNICA LLAVE ACCESO SOLICITUD PROGRAMA OBRA COMUNITARIA BIENESTAR
INFORMACION PERSONALES UNIDOS MEXICANOS ENTIDAD CONSTANCIA DOCUMENTO
PRESENTE AGRADEZCO PARTICIPACION IMPRESION VALIDA DEBE SER ACEPTADA
REALIZAR TODO TRAMITE PAPEL BLANCO NEGRO COLOR
""".split())

MIN_PALABRAS_LEGIBLES = 5


def palabras_legibles(texto):
    t = _normalizar_texto_cached(texto)
    return sum(1 for w in _PATRON_PALABRAS.findall(t) if w in VOCABULARIO)


def convertir_pagina_a_imagen(pagina):
    escala = DPI_OCR / 72.0
    pixmap = pagina.get_pixmap(matrix=fitz.Matrix(escala, escala),
                               colorspace=fitz.csGRAY, alpha=False)
    return Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)


def preparar_imagen(imagen):
    g = ImageOps.grayscale(imagen)
    return ImageEnhance.Contrast(g).enhance(1.5)


def ejecutar_ocr(imagen, psm=6, idioma="spa+eng", motor=None):
    prep = preparar_imagen(imagen)
    try:
        return _ocr_indra(prep, motor)
    finally:
        if prep is not imagen:
            try:
                prep.close()
            except Exception:
                pass


def obtener_texto_pagina(pagina, motor=None):
    try:
        texto_directo = pagina.get_text("text") or ""
    except Exception:
        texto_directo = ""
    texto_directo_limpio = limpiar_texto_ocr(texto_directo)
    norm_dir = _normalizar_texto_cached(texto_directo_limpio)
    if norm_dir and not es_texto_basura(texto_directo_limpio) and (
        len(norm_dir) >= 50
        or marcas_ine_fuertes(norm_dir)
    ):
        return texto_directo_limpio, True
    imagen = convertir_pagina_a_imagen(pagina)
    try:
        t1 = limpiar_texto_ocr(ejecutar_ocr(imagen, motor=motor))
        t1_norm = _normalizar_texto_cached(t1)
        if not es_texto_basura(t1) and (
            (len(t1_norm) >= 50 and palabras_legibles(t1) >= MIN_PALABRAS_LEGIBLES)
            or marcas_ine_fuertes(t1_norm)
            or es_curp_exacto(t1_norm)
            or es_acta_nacimiento(t1_norm)
            or evidencia_solicitud(t1)[0]
            or es_constancia_domicilio_municipal(t1)
            or es_recibo_predial(t1)
        ):
            return t1, False
        # Segundo intento rotado 180° solo si la lectura normal no fue concluyente
        girada = imagen.transpose(Image.Transpose.ROTATE_180)
        try:
            t2 = limpiar_texto_ocr(_ocr_indra(girada, motor))
        finally:
            girada.close()
        return (texto_directo_limpio + "\n" + t1 + "\n" + t2), False
    finally:
        imagen.close()


def pagina_a_gris(pagina, dpi):
    esc = dpi / 72.0
    pix = pagina.get_pixmap(matrix=fitz.Matrix(esc, esc),
                            colorspace=fitz.csGRAY, alpha=False)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def limpiar_fondo_gris(g, k=2.0):
    d = ImageChops.subtract(_fondo_estimado(g), g)
    d = d.point(lambda v: min(255, int(v * k)))
    return ImageOps.invert(d)


def limpiar_fondo_binaria(g, umbral=60):
    d = ImageChops.subtract(_fondo_estimado(g), g)
    return d.point(lambda v: 0 if v > umbral else 255)


def limpiar_adaptativo(g, bloque=41, c=15):
    if not _TIENE_CV2:
        return limpiar_fondo_binaria(g, umbral=60)
    try:
        arr = _np.array(g)
        b = _cv2.adaptiveThreshold(
            arr, 255, _cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            _cv2.THRESH_BINARY, bloque, c)
        return Image.fromarray(b)
    except Exception:
        return limpiar_fondo_binaria(g, umbral=60)


def ocr_crudo(imagen, psm=6, idioma="spa+eng", motor=None):
    return _ocr_indra(imagen, motor)


VARIANTES_REFORZADAS = [
    (DPI_REFORZADO_BAJO, "gris", 6),
    (DPI_REFORZADO_ALTO, "adapt", 11),
]


def _imagen_variante(g, modo):
    if modo == "gris":
        return limpiar_fondo_gris(g)
    if modo == "adapt":
        return limpiar_adaptativo(g)
    return limpiar_fondo_binaria(g)


def ocr_por_bloques(gris, filas=2, cols=2, solape=0.10, motor=None):
    try:
        w, h = gris.size
        textos = []
        for r in range(filas):
            for c in range(cols):
                x0 = max(0, int((c / cols - solape) * w))
                y0 = max(0, int((r / filas - solape) * h))
                x1 = min(w, int(((c + 1) / cols + solape) * w))
                y1 = min(h, int(((r + 1) / filas + solape) * h))
                celda = gris.crop((x0, y0, x1, y1))
                limpia = limpiar_adaptativo(celda)
                textos.append(limpiar_texto_ocr(ocr_crudo(limpia, motor=motor)))
        return "\n".join(textos)
    except Exception:
        return ""


def _clasificar_rapido(texto, pagina):
    t = _normalizar_texto_cached(texto)
    tipo, _, _, _, descartar = clasificar_pagina(t, pagina)
    return (tipo in ("SOLICITUD", "CURP", "INE") or tipo in PROVEEDORES) and not descartar


def lectura_reforzada(pagina, texto_base, stop_event=None, motor=None):
    acumulado = texto_base

    def _parado():
        return stop_event is not None and stop_event.is_set()

    if _parado():
        return acumulado, None, ""
    g_alta = pagina_a_gris(pagina, DPI_RECORTE)
    grises = {DPI_RECORTE: g_alta}
    caja = caja_contenido(g_alta)
    if caja:
        ancho_hoja, alto_hoja = g_alta.size
        ancho_rec = caja[2] - caja[0]
        alto_rec = caja[3] - caja[1]
        recorte = g_alta.crop(caja)
        w_r, h_r = recorte.size
        recorte_zoom = (
            recorte.resize((int(w_r * 2.0), int(h_r * 2.0)), RES_BILINEAR)
            if (w_r < 1800 or h_r < 1800) else recorte
        )
        recorte_auto = ImageOps.autocontrast(recorte_zoom, cutoff=2)
        for nombre_modo, img in (
            ("auto_zoom", recorte_auto),
            ("gris_zoom", limpiar_fondo_gris(recorte_zoom)),
            ("adapt_zoom", limpiar_adaptativo(recorte_zoom)),
            ("auto_zoom_180", recorte_auto.rotate(180, expand=True)),
        ):
            if _parado():
                return acumulado, None, ""
            acumulado += "\n" + limpiar_texto_ocr(ocr_crudo(img, motor=motor))
            if _clasificar_rapido(acumulado, pagina):
                tipo, _, _, _, _ = clasificar_pagina(
                    _normalizar_texto_cached(acumulado), pagina)
                return acumulado, tipo, f"reforzada {nombre_modo}"
        recorte_es_enorme = (
            ancho_rec * alto_rec
            > UMBRAL_RECORTE_ENORME * ancho_hoja * alto_hoja
        )
        if recorte_es_enorme:
            if _parado():
                return acumulado, None, ""
            acumulado += "\n" + ocr_por_bloques(g_alta, motor=motor)
            if _clasificar_rapido(acumulado, pagina):
                tipo, _, _, _, _ = clasificar_pagina(
                    _normalizar_texto_cached(acumulado), pagina)
                return acumulado, tipo, "reforzada OCR por bloques 2x2"
        for nombre_modo, img in (
            ("gris",  limpiar_fondo_gris(recorte)),
            ("adapt", limpiar_adaptativo(recorte)),
        ):
            if _parado():
                return acumulado, None, ""
            acumulado += "\n" + limpiar_texto_ocr(ocr_crudo(img, motor=motor))
            if _clasificar_rapido(acumulado, pagina):
                tipo, _, _, _, _ = clasificar_pagina(
                    _normalizar_texto_cached(acumulado), pagina)
                return acumulado, tipo, (
                    f"reforzada recorte {nombre_modo}")

    for n, (dpi, modo, _) in enumerate(VARIANTES_REFORZADAS, start=1):
        if _parado():
            return acumulado, None, ""
        if dpi not in grises:
            grises[dpi] = pagina_a_gris(pagina, dpi)
        img = _imagen_variante(grises[dpi], modo)
        acumulado += "\n" + limpiar_texto_ocr(ocr_crudo(img, motor=motor))
        if _clasificar_rapido(acumulado, pagina):
            tipo, _, _, _, _ = clasificar_pagina(
                _normalizar_texto_cached(acumulado), pagina)
            return acumulado, tipo, f"reforzada #{n} ({modo} {dpi}dpi)"

    if _parado():
        return acumulado, None, ""
    if DPI_REFORZADO_BAJO not in grises:
        grises[DPI_REFORZADO_BAJO] = pagina_a_gris(pagina, DPI_REFORZADO_BAJO)
    g_base = grises[DPI_REFORZADO_BAJO]
    for ang in (180, 90, 270):
        if _parado():
            return acumulado, None, ""
        g_rot = g_base.rotate(ang, expand=True)
        img = limpiar_fondo_gris(g_rot)
        acumulado += "\n" + limpiar_texto_ocr(ocr_crudo(img, motor=motor))
        if _clasificar_rapido(acumulado, pagina):
            tipo, _, _, _, _ = clasificar_pagina(
                _normalizar_texto_cached(acumulado), pagina)
            return acumulado, tipo, f"reforzada rot {ang}°"

    return acumulado, None, ""


# ============================================================
# Análisis de una página
# ============================================================

def analizar_pagina(pagina, num_pag, total_pag, debug=False,
                    stop_event=None, etapa=lambda _: None, lectura_inicial=None,
                    motor_solicitud=None, motor=None):
    motor_activo = motor or motor_solicitud
    if lectura_inicial is None:
        etapa("Extrayendo texto y leyendo OCR inicial")
        lectura_inicial = obtener_texto_pagina(pagina, motor=motor_activo)
    texto, es_digital = lectura_inicial
    ratio = analizar_contenido_visual(pagina)
    t = _normalizar_texto_cached(texto)

    def res(tipo, dudosa=False, nota="", texto_final=None, descartar=False):
        return {"tipo": tipo, "dudosa": dudosa, "nota": nota,
                "ratio": ratio, "descartar": descartar,
                "texto": texto_final if texto_final is not None else texto,
                "preview": t[:300] if debug else ""}

    etapa("Verificando texto y tipo de documento")
    tipo, conf, dudosa, nota, descartar = clasificar_pagina(t, pagina)
    if (motor_activo and not es_digital
            and tipo in (None, "INE", "ACTA_CONFORMACION", "FORMATO_PROGRAMA")
            and not (stop_event is not None and stop_event.is_set())
            and indicios_solicitud_tenue(texto)
            and not marcas_ine_fuertes(t)):
        etapa("Reforzando contraste del oficio de solicitud")
        with imagen_acta(pagina, 300) as imagen:
            oficio = recuperar_oficio_tenue(imagen, motor_activo)
        if oficio:
            return res("SOLICITUD", nota="oficio de solicitud corroborado", texto_final=oficio)
    if tipo in ("SOLICITUD", "CURP", "INE") or tipo in PROVEEDORES:
        return res(tipo, dudosa, nota, descartar=False)
    if tipo in TIPOS_NO_EXTRAIBLES:
        return res(tipo, False, nota, descartar=True)
    if tipo == "VACIA":
        return res("VACIA", False, "", descartar=True)

    if len(t) < 3 and ratio < UMBRAL_PIXELES_OSCUROS:
        return res("VACIA", False, "", descartar=True)

    doc_prog = detectar_documento_programa_2026(texto)
    if doc_prog is not None:
        return res(doc_prog, False, "documento del programa",
                   texto_final=texto, descartar=True)

    if es_expediente_tecnico_2026(texto):
        return res("EXPEDIENTE_TECNICO", False, "expediente técnico 2026",
                   texto_final=texto, descartar=True)

    if (not marcas_ine_fuertes(t) and not es_curp_exacto(t) and not es_acta_nacimiento(t)
            and (es_acta_asamblea(t) or es_hoja_interior_acta_cobi(texto)
                 or es_caratula(t) or es_lista_asistencia(t)
                 or es_reporte_fotografico(t) or es_formato_observaciones(t)
                 or detectar_plantilla_programa_difusa(t) is not None)):
        return res("FORMATO_PROGRAMA", False, "formato del programa",
                   texto_final=texto, descartar=True)

    acumulado = texto
    if not es_digital:
        etapa("OCR reforzado de la página")
        acumulado, tipo_oc, desc = lectura_reforzada(
            pagina, texto, stop_event=stop_event, motor=motor_activo)
        if tipo_oc in ("SOLICITUD", "CURP", "INE") or tipo_oc in PROVEEDORES:
            ta = _normalizar_texto_cached(acumulado)
            if es_acta_nacimiento(ta) or evaluar_acta(ta)[0] == "ACTA":
                return res("ACTA_NACIMIENTO", False, "acta de nacimiento (reforzada)",
                           texto_final=acumulado, descartar=True)
            tipo_re, _, dud_re, nota_re, desc_re = clasificar_pagina(ta, pagina)
            if (tipo_re in ("SOLICITUD", "CURP", "INE") or tipo_re in PROVEEDORES) and not desc_re:
                nota_final = desc
                if nota_re:
                    nota_final += f", {nota_re}"
                return res(tipo_re, dud_re, nota_final, texto_final=acumulado)
            if tipo_re in TIPOS_NO_EXTRAIBLES:
                return res(tipo_re, False, f"{tipo_re} (reforzada)",
                           texto_final=acumulado, descartar=True)

    ta = _normalizar_texto_cached(acumulado)
    if es_constancia_domicilio_municipal(acumulado):
        return res("RECIBO_DOMICILIO", False, "constancia de domicilio municipal",
                   texto_final=acumulado, descartar=False)
    if es_recibo_predial(acumulado):
        return res("RECIBO_PREDIAL", False, "recibo de impuesto predial",
                   texto_final=acumulado, descartar=False)
    doc_prog_acum = detectar_documento_programa_2026(acumulado)
    if doc_prog_acum is not None:
        return res(doc_prog_acum, False, "documento del programa",
                   texto_final=acumulado, descartar=True)
    if es_acta_nacimiento(ta) or evaluar_acta(ta)[0] == "ACTA":
        return res("ACTA_NACIMIENTO", False, "acta de nacimiento",
                   texto_final=acumulado, descartar=True)
    if es_recibo_cfe(ta) or es_recibo_telmex(ta) or es_recibo_telefono_generico(ta):
        return res("RECIBO_CFE_TELMEX", False, "recibo de servicio",
                   texto_final=acumulado, descartar=True)
    if es_constancia_sat(ta):
        return res("CONSTANCIA_SAT", False, "constancia de situación fiscal",
                   texto_final=acumulado, descartar=True)

    forma = perfil_forma(pagina)
    hits, patron = pistas_curp(ta)
    pistas = hits + (1 if patron else 0)
    desc_forma = (f"forma {forma['tipo']}: ocupa {forma['ocup']*100:.0f}%, "
                  f"bloque {forma['cob']*100:.0f}%, pistas CURP {pistas}")

    # Blindaje: solo asignar INE si existen indicios reales de credencial o QR válido
    ok_vis_ine, desc_vis_ine = es_ine_pagina_o_texto(
        ta, pagina, usar_auxiliar_codigos=True, permitir_heuristica_qr=True)
    if ok_vis_ine:
        return res("INE", True, desc_vis_ine + " - " + desc_forma, texto_final=acumulado)

    if forma["tipo"] == "DENSO":
        if es_curp_exacto(ta):
            return res("CURP", False,
                       "mucho texto + evidencia fuerte CURP - " + desc_forma,
                       texto_final=acumulado)
        comp_ta = _texto_compacto_cached(ta)[:MAX_CHARS_TOLERANTE]
        marc_ta = contar_marcadores_unicos(ta, comp_ta)
        if patron and (hits >= 2 or marc_ta >= 1):
            return res("CURP", False,
                       "mucho texto + patrón CURP y pistas - " +
                       desc_forma, texto_final=acumulado)
        return res("REVISAR", False,
                   "mucho texto sin marcas de INE ni otro documento - " +
                   desc_forma, texto_final=acumulado)

    if forma["tipo"] == "COMPACTO":
        if _tiene_indicios_recibo_o_ajeno_ine(ta):
            return res("REVISAR", False, "posible comprobante o formato tenue - " + desc_forma,
                       texto_final=acumulado)
        return res("REVISAR", False,
                   "poco texto sin marcas de credencial - " + desc_forma,
                   texto_final=acumulado)

    return res("REVISAR", False,
               "forma intermedia sin marcas de INE - " + desc_forma,
               texto_final=acumulado)


# ============================================================
# Análisis paralelo de páginas
# ============================================================

def _resultado_error(mensaje):
    return {"tipo": "REVISAR", "dudosa": False, "nota": f"error: {mensaje}",
            "ratio": 0.0, "descartar": False, "texto": "", "preview": ""}


def _analizar_paginas_por_orden(ruta, n_paginas, diagnostico, stop_event,
                         pausa_event, n_workers, motor, seleccion, estado):
    buscar_actas = "ACTA" in seleccion
    solo_actas = seleccion == {"ACTA"}
    solo_solicitud = seleccion == {"SOLICITUD"}

    _tls = threading.local()

    def _obtener_doc_hilo():
        doc_hilo = getattr(_tls, "doc", None)
        if doc_hilo is None or getattr(_tls, "ruta", None) != ruta or doc_hilo.is_closed:
            if doc_hilo is not None and not doc_hilo.is_closed:
                try:
                    doc_hilo.close()
                except Exception:
                    pass
            doc_hilo = fitz.open(ruta)
            _tls.doc = doc_hilo
            _tls.ruta = ruta
        return doc_hilo

    def _analizar(idx):
        def etapa(accion):
            estado(idx + 1, n_paginas, accion)

        try:
            etapa("Abriendo página")
            doc = _obtener_doc_hilo()
            pagina = doc[idx]
            if solo_solicitud:
                texto = analizar_solicitud_escaneada(pagina, motor, etapa, stop_event)
                if texto is None:
                    return None
                return {"tipo": "SOLICITUD", "texto": texto,
                        "nota": "petición de ingreso corroborada", "dudosa": False,
                        "preview": ""}
            if "CARTA" in seleccion:
                carta = analizar_carta_escaneada(pagina, motor, etapa, stop_event)
                if carta:
                    return carta
                if seleccion == {"CARTA"}:
                    return None
            lectura_inicial = None
            if buscar_actas:
                etapa("Lectura inicial para actas")
                # obtener_texto_pagina conserva la capa digital solo si es legible;
                # si está vacía, corrupta o es ruido, recurre a Indra OCR.
                lectura_inicial = obtener_texto_pagina(pagina, motor=motor)
            if buscar_actas:
                tipo, texto, nota = analizar_acta(
                    pagina, motor, etapa, stop_event,
                    texto_inicial=lectura_inicial[0] if lectura_inicial is not None else None)
                if tipo == "ACTA" or solo_actas:
                    return {"tipo": tipo, "texto": texto, "nota": nota,
                            "dudosa": False, "preview": ""}
            if stop_event is not None and stop_event.is_set():
                return None
            resultado = analizar_pagina(pagina, idx, n_paginas, debug=diagnostico,
                                        stop_event=stop_event, etapa=etapa,
                                        lectura_inicial=lectura_inicial,
                                        motor_solicitud=motor if "SOLICITUD" in seleccion else None,
                                        motor=motor)
            if buscar_actas:
                resultado["acta_pendiente"] = tipo == "REVISAR"
                if resultado["tipo"] == "ACTA":
                    resultado["tipo"] = "REVISAR"
            return resultado
        except Exception as exc:
            return _resultado_error(str(exc))

    def limite():
        return n_workers() if callable(n_workers) else n_workers

    proximas = siguiente = 0
    pendientes = {}
    terminadas = {}
    max_hilos = 1 if solo_solicitud else min(
        n_paginas, N_CORES_MAX if callable(n_workers) else max(1, n_workers))
    with ThreadPoolExecutor(max_workers=max(1, max_hilos)) as ex:
        try:
            while siguiente < n_paginas:
                detenido = stop_event is not None and stop_event.is_set()
                pausado = pausa_event is not None and pausa_event.is_set()
                if siguiente in terminadas:
                    resultado = terminadas.pop(siguiente)
                    siguiente += 1
                    yield siguiente - 1, resultado
                    continue
                tope = min(max_hilos, max(1, limite()))
                # Mantener ocupados los trabajadores: el límite se aplica a las
                # tareas que siguen ejecutándose, no a la distancia respecto de
                # la página que se entrega en orden. Así, si una página tarda más,
                # los demás hilos pueden continuar con las páginas siguientes.
                while (not detenido and not pausado and proximas < n_paginas
                       and len(pendientes) < tope):
                    pendientes[ex.submit(_analizar, proximas)] = proximas
                    proximas += 1
                if pendientes:
                    listos, _ = wait(pendientes, timeout=.15, return_when=FIRST_COMPLETED)
                    for futuro in listos:
                        terminadas[pendientes.pop(futuro)] = futuro.result()
                elif pausado and not detenido:
                    time.sleep(.15)
                else:
                    break
        finally:
            for futuro in pendientes:
                futuro.cancel()
            doc_hilo = getattr(_tls, "doc", None)
            if doc_hilo is not None and not doc_hilo.is_closed:
                try:
                    doc_hilo.close()
                except Exception:
                    pass


# ============================================================
# Huellas de plantillas del programa y coincidencia difusa
# ============================================================

PLANTILLAS_PROGRAMA_2_3_23 = {
    "MEMO_SUFICIENCIA_PRESUPUESTAL": (
        "SOLICITUD DE SUFICIENCIA PRESUPUESTAL",
        "MINISTRACION DE RECURSO",
        "LAS FIRMAS AQUI CONTENIDAS SON PARA CONTROL INTERNO",
    ),
    "CARATULA_DATOS_GENERALES_2026": (
        "CARATULA DE DATOS GENERALES DEL PROYECTO",
        "INDICADORES GENERALES DEL MUNICIPIO",
        "DECLARATORIA DE ALERTA DE GENERO",
    ),
    "OFICIO_APROBACION_2026": (
        "APROBACION DE PROYECTO",
        "EL PROYECTO SOLICITADO SE APRUEBA",
        "CGDCTS-DCAD",
    ),
    "RECIBO_AYUDA_SOCIAL_2026": (
        "RECIBO DE ENTREGA DE AYUDA SOCIAL",
        "RECIBO A MI ENTERA SATISFACCION LA APORTACION",
        "PRIMERA DE DOS MINISTRACIONES",
    ),
}


def similaridad_difusa(a, b):
    if not a or not b:
        return 0.0
    sa = _normalizar_texto_cached(a)
    sb = _normalizar_texto_cached(b)
    if not sa or not sb:
        return 0.0
    if sa in sb or sb in sa:
        return 1.0
    return SequenceMatcher(None, sa, sb).ratio()


def detectar_plantilla_programa_difusa(texto, umbral=0.78):
    if not texto:
        return None
    texto_n = _normalizar_texto_cached(texto)
    for clave, frases in PLANTILLAS_PROGRAMA_2_3_23.items():
        aciertos = 0
        for frase in frases:
            if contiene(texto_n, frase):
                aciertos += 1
            else:
                fn = _normalizar_texto_cached(frase)
                paso = max(1, len(fn) // 4)
                largo = min(len(texto_n), len(fn) + 20)
                mejor = 0.0
                for idx in range(0, max(1, len(texto_n) - largo + 1), paso):
                    ratio = similaridad_difusa(texto_n[idx:idx + largo], fn)
                    if ratio > mejor:
                        mejor = ratio
                if mejor >= umbral:
                    aciertos += 1
        if aciertos >= 2:
            return clave
    return None


# ============================================================
# Guardado y clasificación extendida
# ============================================================

def crear_nombre_salida(ruta_pdf, prefijo_normalizado=False):
    entrada_folio = str(ruta_pdf).strip().upper()
    if re.fullmatch(r"SB(?:26)?-CGD(?:CTS|P)/[A-Z]{2}[0-9]{1,2}/"
                    r"(?:[A-Z]{2}|[0-9]{2})/[0-9]{4}(?:\.PDF)?", entrada_folio):
        original = re.sub(r"\.PDF$", "", entrada_folio)
    else:
        original = Path(ruta_pdf).stem.strip().upper()
    asamblea = re.fullmatch(
        r"[A-Z]{3}[0-9]{2}_E[0-9]+_[0-9]+_([A-Z]{2}[0-9]+)_"
        r"([A-Z]{2}|[0-9]{2})_([0-9]{4})_ACTA_DE_ASAMBLEA", original)
    if asamblea:
        return "".join(asamblea.groups()) + ".pdf"

    entrada = original
    original = re.sub(
        r"^[0-9]+[ ._\-]+(?=SB(?:26)?[ ._\-]*CGD(?:CTS|P))", "", original)
    folio = re.fullmatch(
        r"(SB(?:26)?)([.\-‐‑–— _/]*)(CGDCTS|CGDP)[.\-‐‑–— _/]*"
        r"([A-Z]{2}[0-9]{1,2})[.\-‐‑–— _/]*"
        r"([A-Z]{2}|[0-9]{2})?[.\-‐‑–— _/]*([0-9]{4})"
        r"(?:-[0-9]{4}|_M[._ -]?[0-9]+[._ -]D)?", original)
    if folio:
        sb, separador, programa, zona, municipio, consecutivo = folio.groups()
        if re.fullmatch(r"1100 +SB\.CGDP\.TP12\.HU\.0002", entrada):
            consecutivo = ""
        return sb + "-" + programa + zona + (municipio or "") + consecutivo + ".pdf"

    nombre = clave_archivo(original)
    if not nombre:
        raise ValueError("El PDF de origen no tiene un nombre utilizable.")
    prefijo = re.match(r"^(SB26|SB)[-‐‑–—]", original)
    if prefijo:
        base = prefijo[1]
        nombre = base + "-" + nombre[len(base):]
    elif nombre.startswith("SB26") and len(nombre) > 4:
        nombre = "SB26-" + nombre[4:]
    elif (nombre.startswith("SB")
          and not nombre.startswith("SB26")
          and len(nombre) > 2):
        nombre = "SB-" + nombre[2:]
    return nombre + ".pdf"


def _ruta_salida_unica(carpeta, nombre):
    """Devuelve una ruta libre; nunca sobrescribe un PDF ya existente."""
    carpeta = Path(carpeta)
    base = Path(nombre)
    candidata = carpeta / base.name
    numero = 2
    while candidata.exists():
        candidata = carpeta / f"{base.stem}__{numero}{base.suffix}"
        numero += 1
    return candidata


def guardar_paginas(doc_orig, paginas, archivo_salida, ruta_original):
    if not paginas:
        return
    archivo_salida = Path(archivo_salida)
    if archivo_salida.resolve() == Path(ruta_original).resolve():
        raise RuntimeError("SEGURIDAD: salida == entrada")
    archivo_salida.parent.mkdir(parents=True, exist_ok=True)
    temporal = archivo_salida.with_name(archivo_salida.stem + ".tmp.pdf")
    if temporal.exists():
        temporal.unlink()
    nuevo = fitz.open()
    try:
        for p in paginas:
            nuevo.insert_pdf(doc_orig, from_page=p, to_page=p)
        nuevo.save(str(temporal))
    finally:
        nuevo.close()
    os.replace(str(temporal), str(archivo_salida))


IDIOMA = "spa+eng"


def leer_ocr(pagina, motor, reforzar=False, invertida=False):
    dpi = 250 if reforzar else (200 if invertida else 175)
    pix = pagina.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    try:
        if reforzar or invertida:
            if invertida:
                img = img.transpose(Image.Transpose.ROTATE_180)
            img = ImageOps.autocontrast(img.filter(ImageFilter.MedianFilter(3)), cutoff=1)
        return _ocr_indra(img, motor)
    finally:
        try:
            img.close()
        except Exception:
            pass


def normalizar(texto):
    texto = unicodedata.normalize("NFKD", texto.upper())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return re.sub(r"[^A-Z0-9]+", " ", texto).strip()


def es_ticket_pago_cfe(texto):
    lineas = [normalizar(linea) for linea in texto.splitlines()]
    encabezado = " ".join(lineas[:20])
    emisores = re.findall(r"COMISION [A-Z ]{3,24}? DE [A-Z]{9,17}", encabezado)
    if not any(SequenceMatcher(None, emisor, "COMISION FEDERAL DE ELECTRICIDAD").ratio() >= .80
               for emisor in emisores):
        return False

    titulos = re.findall(r"\b[A-Z]{8,13} [DU][E2] [BPF]AGO\b", encabezado)
    titulo_pago = any(SequenceMatcher(None, titulo.split()[0], "COMPROBANTE").ratio() >= .62
                      for titulo in titulos)
    medidor = any(re.search(r"\bDE MEDID[A-Z]{1,3}\b", linea) for linea in lineas)
    facturacion = any(re.search(r"\bDE [FPR]ACTURAC[I1][O0]N\b", linea) for linea in lineas)
    return titulo_pago and medidor and facturacion


def clasificar_comprobante(texto, referencia_codificada=False):
    if es_constancia_domicilio_municipal(texto):
        return "RECIBO_DOMICILIO"
    if es_recibo_predial(texto):
        return "RECIBO_PREDIAL"

    palabras = normalizar(texto)
    compacto = palabras.replace(" ", "")

    def contiene(*marcas):
        return any(marca in compacto for marca in marcas)

    importe = contiene("TOTALAPAGAR", "TOTALAPAGRR", "LIMITEDEPAGO",
                       "PAGARANTES", "SALDOALCORTE", "FECHALIMITE")
    periodo = contiene("PERIODOFACTURADO", "PERIODOFACTUR", "MESDEFACTUR",
                       "FECHADECORTE")
    cuenta_tel = contiene("NUMEROTELEFONICO", "NUMERODETELEFONO", "FACTURANO",
                          "NUMERODEFACTURA") or bool(re.search(r"\bTELEFONO\s+\d", palabras))
    cargos_tel = contiene("RESUMENDELESTADODECUENTA", "RESUMENDELRECIBO",
                           "CARGOSDELMES", "SALDOANTERIOR", "SUPAGOGRACIAS")
    emisor_tel = ("TELMEX" in palabras.split() or
                  contiene("TELEFONOSDEMEXICO", "RECIBOTELMEX", "TELECOMUNICACIONESDETELMEX"))
    if emisor_tel and (importe or periodo) and (cuenta_tel or cargos_tel or referencia_codificada):
        return "RECIBO_TELMEX"

    numero_servicio = re.search(r"\bSERV[IE]C[I1]O?\s+((?:\d\s*){10,13})(?!\d)", palabras)
    servicio = bool(numero_servicio) or contiene("NODESERVICIO", "DESERVICIO", "NUMERODESERVICIO",
                        "NODEMEDIDOR", "CORTAAPARTIR", "CORTEAPARTIR", "TARIFA", "RMU", "RPU")
    guia_cfe = bool(re.search(r"[CGS]O[NM][SM]UM[OG][A-Z]?[RA]ESPONS(?:AB|AD|SS)L", compacto))
    consumo = guia_cfe or contiene("ENERGIA", "KWH", "LECTURAACTUAL", "LECTURAANTERIOR",
                       "CONSUMORESPONSABLE", "HISTORIALDECONSUMO", "APOYOGUBERNAMENTAL", "COSTOSDELAENERGIA")
    identificador = contiene("APOYOGUBERNAMENTAL", "COSTOSDELAENERGIA",
                             "COMISIONFEDERALDEE", "COMISIONFEDERAL", "CFECONTIGO",
                             "SUMINISTRADORDESERVICIOSBASICOS", "SUMINISTRADORDE")
    emisor_cfe = identificador or "CFE" in palabras.split()
    if not emisor_cfe and (servicio or importe or consumo):
        emisor_cfe = any(
            SequenceMatcher(None, fragmento, "FEDERAL DE ELECTRICIDAD").ratio() >= .70
            for fragmento in re.findall(r"FEDER[A-Z]{1,3} [A-Z]{1,3} [A-Z]{8,16}", palabras))
    if emisor_cfe and (numero_servicio or sum((servicio, importe, periodo, consumo)) >= 2
                       or (referencia_codificada and (servicio or importe or periodo))):
        return "RECIBO"
    if emisor_cfe and (servicio or importe or consumo) and len(compacto) < 600:
        return "RECIBO"
    if servicio and guia_cfe:
        return "RECIBO"
    if (servicio and consumo and (importe or periodo)
            and contiene("CORTAAPARTIR", "NODEMEDIDOR", "RMU", "RPU")
            and contiene("KWH", "LECTURAACTUAL", "LECTURAANTERIOR")):
        return "RECIBO"
    cuenta_tp = contiene("NUMERODECUENTA", "NODECUENTA", "REFERENCIABANCARIA",
                         "REFERENCIADEPAGO", "CUENTATOTALPLAY")
    pago_tp = importe or contiene("PRONTOPAGO", "PRECIODELISTA", "PAGOREGULAR")
    if contiene("TOTALPLAY") and pago_tp and (cuenta_tp or periodo or referencia_codificada):
        return "RECIBO_TOTALPLAY"
    if es_ticket_pago_cfe(texto):
        return "RECIBO"
    return ""


def es_carta_compromiso(texto):
    encabezados = (normalizar(linea) for linea in texto.splitlines()[:32])
    titulo = any(re.fullmatch(r"\s*(?:\d+\s+)?CARTA\s*COMPROMISO(?: PARA .{1,120})?", linea)
                 for linea in encabezados)
    cuerpo = normalizar(texto).replace(" ", "")
    obligacion = any(marca in cuerpo for marca in (
        "ADMINISTRARYEJERCER", "MECOMPROMETO", "NOSCOMPROMETEMOS",
        "COMPROMISOYOBLIGACION", "UTILIZARYDESTINARLOSRECURSOS"))
    return titulo and obligacion


_PATRONES_CARTA = (
    r"(?:C|L)ART[A4]?C[O0]M?P?R[O0]MIS[O0]",
    r"(?:ADMINISTR|ACDRRIMISTR).{0,10}EJERCER|EJERCER(?:LOS|JOS|LS)RECUR",
    r"RENDI[RCPEM]{0,6}[O0S]{0,3}CUEN|CUENTASSOBREELUSO|RENDIREMOSCUEN",
    r"OBLIGACI.{0,12}UTILIZAR|DESTINARLOSRECUR|INCUMPLIMIENTO|"
    r"DEVOLUCIONDELOSRECUR|CANCELACIONDELOSRECUR",
    r"BIENESTAR|COBI|OBRACOMUNITARIA",
    r"TESORER|ATENTAMENTE",
)
_ANCLAS_CARTA_LEGIBLES = (
    "CARTA COMPROMISO", "COMITE PARA EL BIENESTAR", "OBRA COMUNITARIA",
    "ADMINISTRAR Y EJERCER", "RENDIREMOS CUENTAS", "REGLAS DE OPERACION",
    "UTILIZAR Y DESTINAR LOS RECURSOS", "TITULAR DE LA SECRETARIA DE BIENESTAR",
    "ATENTAMENTE", "PRESIDENTE", "SECRETARIO", "TESORERO", "TESORERA",
)


def evidencia_carta(texto):
    compacto = _texto_compacto_cached(texto)
    inicio = compacto[:450]
    if re.match(r".{0,100}(?:ACTA(?:DE(?:LA)?)?ASAMBLEA|ACTADECONFORMACION|"
                r"SOLICITUDDEINGRESO|LISTADEASISTENCIA|ACTADENACIMIENTO)", inicio):
        return False, False
    titulo, ejercicio, cuentas, obligacion, programa, firmas = (
        bool(re.search(patron, inicio if i == 0 else compacto))
        for i, patron in enumerate(_PATRONES_CARTA)
    )
    confirmada = (titulo and programa and (
        ejercicio or cuentas or obligacion or es_carta_compromiso(texto)
    )) or (ejercicio and cuentas and obligacion and programa and firmas)
    indicios = titulo or ejercicio or cuentas or obligacion
    return confirmada, indicios


def analizar_carta_escaneada(pagina, motor, etapa, stop_event):
    def detenida():
        return stop_event is not None and stop_event.is_set()

    def leer(imagen):
        return _ocr_indra(imagen, motor)

    def resultado(texto):
        normalizado = normalizar(texto)
        legibles = sum(frase in normalizado for frase in _ANCLAS_CARTA_LEGIBLES)
        calidad = (4 * legibles + palabras_legibles(texto), legibles)
        return {"tipo": "CARTA", "texto": texto, "calidad_carta": calidad,
                "dudosa": False, "preview": ""}

    if detenida():
        return None
    etapa("OCR de carta compromiso")
    gris = pagina_a_gris(pagina, 180)
    texto = leer(gris)
    confirmada, indicios = evidencia_carta(texto)
    if confirmada:
        return resultado(texto)
    if detenida():
        return None

    normalizado = normalizar(texto)
    if not indicios and (es_acta_nacimiento(normalizado) or es_curp_exacto(normalizado)
                        or marcas_ine_fuertes(normalizado) or clasificar_comprobante(texto)):
        return None

    etapa("Comprobando carta compromiso con giro de 180°")
    girada = gris.transpose(Image.Transpose.ROTATE_180)
    texto_girado = leer(girada)
    confirmada, indicios_giro = evidencia_carta(texto_girado)
    if confirmada:
        return resultado(texto_girado)

    if not detenida() and (indicios or indicios_giro or not texto.strip() or not texto_girado.strip()
                          and len(obtener_palabras(texto)) < 35):
        etapa("Reforzando contraste de carta compromiso")
        alta = pagina_a_gris(pagina, 280)
        if indicios_giro and not indicios:
            alta = alta.transpose(Image.Transpose.ROTATE_180)
        realce = ImageChops.subtract(alta, alta.filter(ImageFilter.BoxBlur(18)), offset=225)
        texto = leer(ImageOps.autocontrast(realce, cutoff=2))
        if evidencia_carta(texto)[0]:
            return resultado(texto)
    return None


def clasificar(texto):
    t = normalizar(texto).replace(" ", "")
    cab = normalizar(" ".join(texto.splitlines()[:32])).replace(" ", "")

    if es_cotizacion(texto):
        return "COTIZACION"
    if es_cedula_profesional(texto):
        return "CEDULA_PROFESIONAL"

    def hay(*frases):
        return any(f in t for f in frases)

    if es_carta_compromiso(texto):
        return "CARTA"
    if (detectar_documento_programa_2026(texto) is not None
            or es_expediente_tecnico_2026(texto)
            or es_hoja_interior_acta_cobi(texto)):
        return "ASAMBLEA O FORMATO DEL PROGRAMA"
    if (re.search(r"ACTA(?:DE(?:LA)?)?ASAMBLEA|ACTA.{0,18}CONFORMA.{0,20}COMIT", cab)
            or ("COMIT" in cab and "BIENESTAR" in cab and
                any(f in cab for f in ("CONFORMA", "ANEXOALACTA", "CARATULA", "ASAMBLEA")))
            or hay("ORDENDELDIA", "LISTADEASISTENCIA", "EVIDENCIAFOTOGRAFICA",
                   "FORMATODEOBSERVACIONES", "SOLICITUDDEINGRESOALPROGRAMA")
            or (hay("ESTECOBI", "DELCOBI") and hay("ASAMBLEA", "PROYECTO", "OBRACOMUNITARIA"))):
        return "ASAMBLEA O FORMATO DEL PROGRAMA"
    cuerpo_principal = re.split(r"ANOTACIONES|LAPRESENTEACTA(?:SERELACIONA|SEREFIERE|HACE)", t, maxsplit=1)[0]
    inicio_nacimiento = re.search(r"(?:EXTRACTO|ACTA)DENACIMIENTO", cab)
    reconocimiento = re.search(r"ACTADERECONOC|RECONOCIMIENTODEHIJ", cuerpo_principal)
    if ((reconocimiento and (not inicio_nacimiento or reconocimiento.start() < inicio_nacimiento.start()))
            or any(f in cuerpo_principal for f in ("PERSONAQUEOTORGASUCONSENTIMIENTO", "RECONOCEDOR"))
            and not inicio_nacimiento):
        return "RECONOCIMIENTO"
    comprobante = clasificar_comprobante(texto)
    if comprobante:
        return comprobante
    residencia = hay("AVECINDAD", "VENIDOHABITANDO", "TIENESUDOMICILIO", "TENIDOSUDOMICILIO",
                     "RADICADO", "CONTINUAYPUBLICA", "RESIDEEN", "DOMICILIOUBICADOEN", "ESVECIN")
    municipal = hay("MUNICIPAL", "AYUNTAMIENTO", "MUNICIPIO")
    if municipal and residencia and (hay("VECINDAD", "CONSTANCIADEDOMICILIO", "CONSTANCIADERESIDENCIA") or
            (hay("HAGOCONSTAR", "HACERCONSTAR") and hay("DOMICILIO"))):
        return "RECIBO_DOMICILIO"
    if (hay("CREDENCIALPARAVOTAR", "INSTITUTONACIONALELECTORAL", "INSTITUTOFEDERALELECTORAL",
            "CLAVEDEELECTOR", "CLAVEDEELECT0R", "CREDENCIALPAFIAVOTAR", "INSTITLNACIONALELECTORAL")
            or (not hay("ACTADENACIMIENTO", "EXTRACTODENACIMIENTO", "REGISTROCIVIL", "REGISTRODELESTADOCIVIL",
                        "JUEZDELREGISTRO", "JUZGADODELREGISTRO", "CERTIFICACIONENEXTRACTO")
                and tiene_mrz(t))
            or (not hay("CONSTANCIADELACLAVEUNICA", "TELCURP", "RENAPO", "TRAMITEGRATUITO",
                        "ACTADENACIMIENTO", "EXTRACTODENACIMIENTO", "REGISTROCIVIL", "REGISTRODELESTADOCIVIL")
                and re.search(r"[A-Z]{6}[0-9OIL]{8}[HM][0-9OIL]{3}", t)
                and cuenta_coincidencias(texto, MARCAS_INE_DEBILES) >= 1)):
        return "INE"
    if hay("CONSTANCIADELACLAVEUNICA", "TELCURP") or (hay("DERECHOALAIDENTIDAD", "TRAMITEGRATUITO") and hay("RENAPO", "POBLACION")):
        return "CONSTANCIA CURP"
    if es_acta_nacimiento(texto):
        return "ACTA"
    titulo = bool(re.search(r"(ACTA|EXTRACTO)D[E3][NS]A[CG]IM[IL]ENT", t))
    registro = hay("REGISTROCIVIL", "REGISTRODELESTADOCIVIL", "OFICIALIA", "MUNICIPIODEREGISTRO",
                   "ENTIDADDEREGISTRO", "ASENTADAELACTA", "LIBRODENACIMIENTO", "FOLIODESISTEMA",
                   "JUZGADO", "NUMERODEACTA", "IDENTIFICADORELECTR", "REGISTRADO", "CRIP",
                   "HOJAESPECIALPARACERTIFICACION", "CERTIFICACIONENEXTRACTO", "CERTIFICOQUEENELLIBRO",
                   "ARTICULOS848Y849", "ARTICULOS670Y680", "CODIGOCIVILDELESTADODEVERACRUZ",
                   "DIRECTORGENERALDELREGISTROCIVIL", "CODIGODEVERIFICACION")
    nacimiento = hay("FECHADENACIM", "LUGARDENACIM", "HORADENACIM", "FUEPRESENTAD", "DATOSDELREGISTRAD",
                     "DATOSDELAPERSONAREGISTRAD", "DIOALUZ", "PONEPORNOMBRE", "HIJONATURAL", "HIJANATURAL")
    filiacion = hay("DEFILIACION", "DATOSDEFILIA", "DATOSDELOSPADRES", "PADRES", "ABUELO", "NOMBREDELPADRE",
                    "NOMBREDELAMADRE", "PROGENITOR", "TESTIGOSDELACTO")
    autoridad = hay("REGISTROCIVIL", "REGISTRODELESTADOCIVIL", "JUEZDELREGISTRO")
    hecho = re.search(r"(?:NACIO|DIOALUZ)(?:UN|UNA)?(?:NIN|NIF|VARON|MUJER|CRIATURA)", t)
    nombre_inscrito = hay("PONEPORNOMBRE", "PONENPORNOMBRE", "PUSOPORNOMBRE", "PUSIERONPORNOMBRE",
                          "PUSOELNOMBRE", "PUSIERONELNOMBRE", "LLEVARAPORNOMBRE")
    parentesco = hay("HIJALEGITIMA", "HIJOLEGITIMO", "HIJONATURAL", "HIJANATURAL", "HIJADEL", "HIJODEL", "ABUELOSPORLINEA")
    if autoridad and (hecho or nombre_inscrito or parentesco):
        return "ACTA"
    if titulo and (registro or nacimiento or filiacion or re.search(r"ENTIDADDE(?:REGISTR[OA])", t)):
        return "ACTA"
    if (registro and (nacimiento or filiacion)) or (nacimiento and filiacion):
        return "ACTA"
    if titulo and "ESTADOSUNIDOSMEXICANOS" in cab:
        for linea in texto.splitlines()[:80]:
            palabras = normalizar(linea).split()
            for izquierda, derecha in zip(palabras, palabras[1:]):
                if SequenceMatcher(None, izquierda + derecha, "IDENTIFICADORELECTRONICO").ratio() >= .80:
                    return "ACTA"
    if "EXTRACTODENACIMIENTO" in t:
        lineas = [normalizar(linea).replace(" ", "") for linea in texto.splitlines() if linea.strip()]
        for indice, linea in enumerate(lineas):
            if len(linea) <= 36 and "EXTRACTODENACIMIENTO" in linea:
                for renglon in lineas[indice + 1:]:
                    if len(renglon) <= 26 and re.search(r"A[CT]TADE[NS]ACIMIE[NS]TO", renglon):
                        return "ACTA"
    return "REVISAR"


def leer_zonas(pagina, motor):
    import numpy as np
    pix = pagina.get_pixmap(dpi=260, colorspace=fitz.csGRAY, alpha=False)
    gris = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    fondo = gris.filter(ImageFilter.BoxBlur(16))
    diferencia = np.asarray(fondo, dtype=np.int16) - np.asarray(gris, dtype=np.int16)
    binaria = Image.fromarray(np.where(diferencia > 12, 0, 255).astype("uint8"))
    mini = binaria.copy()
    mini.thumbnail((700, 900))

    def alineacion(angulo):
        rotada = mini.rotate(angulo, fillcolor=255)
        perfiles = np.mean(np.asarray(rotada), axis=1)
        return float(np.sum(np.diff(perfiles) ** 2))

    angulo = max([i / 2 for i in range(-16, 17)], key=alineacion)
    binaria = binaria.rotate(angulo, fillcolor=255)
    return _ocr_indra(binaria, motor)


VERSION = "1.2.0"
NOMBRE_CARPETA_SALIDA = "ACTAS DE NACIMIENTO"


def leer_acta_por_regiones(pagina, motor):
    import numpy as np

    def leer_region(x0, y0, x1, y1):
        r = pagina.rect
        clip = fitz.Rect(r.width * x0, r.height * y0, r.width * x1, r.height * y1)
        pix = pagina.get_pixmap(dpi=300, clip=clip, colorspace=fitz.csGRAY, alpha=False)
        gris = Image.frombytes("L", (pix.width, pix.height), pix.samples)
        fondo = gris.filter(ImageFilter.BoxBlur(14))
        dif = np.asarray(fondo, dtype="int16") - np.asarray(gris, dtype="int16")
        limpia = Image.fromarray(np.where(dif > 14, 0, 255).astype("uint8"))
        return _ocr_indra(limpia, motor)

    titulo = leer_region(.05, .04, .95, .32)
    campos = leer_region(.05, .28, .95, .62)
    combinado = titulo + "\n" + campos
    if es_acta_nacimiento(combinado) or clasificar(combinado) == "ACTA":
        return combinado
    return ""


def leer_recibo_tenue(pagina, motor):
    import numpy as np
    pix = pagina.get_pixmap(dpi=300, colorspace=fitz.csGRAY, alpha=False)
    imagen = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    imagen = imagen.filter(ImageFilter.GaussianBlur(1.8))
    fondo = imagen.filter(ImageFilter.BoxBlur(14))
    delta = np.asarray(fondo, dtype="int16") - np.asarray(imagen, dtype="int16")
    limpia = Image.fromarray(np.where(delta > 13, 0, 255).astype("uint8"))
    return _ocr_indra(limpia, motor)


def leer_ticket_cfe(pagina, motor):
    r = pagina.rect
    region = fitz.Rect(.07 * r.width, .067 * r.height, .47 * r.width, .766 * r.height)
    pix = pagina.get_pixmap(dpi=300, clip=region, colorspace=fitz.csGRAY, alpha=False)
    imagen = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    return _ocr_indra(ImageOps.autocontrast(imagen, cutoff=1), motor)


def identificar(pagina, motor):
    texto = pagina.get_text()
    tipo = clasificar(texto)
    if tipo != "REVISAR":
        return tipo, texto
    texto = leer_ocr(pagina, motor)
    tipo = clasificar(texto)
    if tipo == "REVISAR":
        regiones = leer_acta_por_regiones(pagina, motor)
        if regiones:
            return "ACTA", texto + "\f" + regiones
    inicial = texto
    if tipo == "REVISAR":
        extra = leer_ocr(pagina, motor, True)
        tipo = clasificar(extra)
        if tipo != "REVISAR":
            texto = texto + "\f" + extra if tipo == "ACTA" else extra
    if tipo == "REVISAR":
        zona = leer_zonas(pagina, motor)
        tipo = clasificar(zona)
        texto = texto + "\f" + zona if tipo == "ACTA" else zona
    if tipo == "REVISAR":
        texto_girado = leer_ocr(pagina, motor, invertida=True)
        tipo = clasificar(texto_girado)
        if tipo != "REVISAR":
            texto = texto_girado
    if tipo == "REVISAR":
        recuperado = leer_recibo_tenue(pagina, motor)
        comprobante = clasificar(inicial + "\n" + recuperado)
        if comprobante in PROVEEDORES:
            return comprobante, recuperado
    if tipo == "REVISAR":
        ticket = leer_ticket_cfe(pagina, motor)
        if es_ticket_pago_cfe(ticket):
            return "RECIBO", ticket
    return tipo, texto


TIPOS = {
    "CARATULA_COBI": "Carátula de datos generales del COBI",
    "SOLICITUD": "Solicitudes",
    "ACTA_ASAMBLEA": "Acta de asamblea",
    "INE": "INE",
    "CURP": "CURP",
    "ACTA": "Actas de nacimiento",
    "VECINDAD": "Constancias de domicilio o vecindad",
    "RECIBO": "Comprobantes de domicilio",
    "OFICIOS": "Oficios",
    "CARTA": "Cartas compromiso",
    "CARATULA_PROYECTO": "Carátula de datos de proyecto",
    "EXPEDIENTE_TECNICO": "Expediente técnico",
    "RECIBO_REP_CONC": "Recibo, reportes y conclusión",
}
CARPETAS = {
    "CARATULA_COBI": "CARATULA_COBI",
    "SOLICITUD": "SOLICITUDES",
    "ACTA_ASAMBLEA": "ACTAS_ASAMBLEA",
    "INE": "INE",
    "CURP": "CURP",
    "ACTA": "ACTAS_DE_NACIMIENTO",
    "VECINDAD": "CONSTANCIAS",
    "RECIBO": "COMPROBANTES_DE_DOMICILIO",
    "OFICIOS": "OFICIOS",
    "CARTA": "CARTAS_COMPROMISO",
    "CARATULA_PROYECTO": "CARATULA_PROYECTO",
    "EXPEDIENTE_TECNICO": "EXPEDIENTE_TECNICO",
    "RECIBO_REP_CONC": "RECIBO_REPORTES_CONCLUSION",
}
PROVEEDORES = {
    "RECIBO": "CFE",
    "RECIBO_TELMEX": "TELMEX",
    "RECIBO_TOTALPLAY": "TOTALPLAY",
    "RECIBO_DOMICILIO": "CONSTANCIA_DOMICILIO",
    "RECIBO_PREDIAL": "PREDIAL",
}
TIPOS_ORIGINALES = frozenset({"INE", "CURP", "SOLICITUD"})
SELECCION_INICIAL = TIPOS_ORIGINALES
TIPOS_NO_EXTRAIBLES = frozenset({
    "ACTA_NACIMIENTO", "EXPEDIENTE_TECNICO", "FORMATO_PROGRAMA",
    "RECIBO_CFE_TELMEX", "CONSTANCIA_SAT",
    "ACTA_CONFORMACION", "LISTA_ASISTENCIA", "FORMATO_OBSERVACIONES",
    "EVIDENCIA_FOTOGRAFICA", "OFICIO_MEMORANDUM", "VALIDACION_PROYECTO",
    "CARATULA_PROYECTO", "OFICIO_APROBACION", "PRESUPUESTO_DETALLADO",
    "NUMEROS_GENERADORES", "CROQUIS_PROYECTO", "CALENDARIO_EJECUCION",
    "RECIBO_AYUDA_SOCIAL", "REPORTE_AVANCE", "ACTA_CONCLUSION",
    "COTIZACION", "CEDULA_PROFESIONAL",
})


def guardar_extra(doc, paginas, destino, nombre):
    if not paginas:
        return
    destino.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destino, suffix=".tmp", delete=False) as tmp:
        temporal = Path(tmp.name)
    try:
        with fitz.open() as salida:
            for indice in paginas:
                salida.insert_pdf(doc, from_page=indice, to_page=indice)
            salida.save(temporal, garbage=3, deflate=True)
        os.replace(temporal, destino / nombre)
    finally:
        temporal.unlink(missing_ok=True)


ACTAS_MINIMAS = 5

_MARCAS_ACTA = {
    # Se admiten pérdidas frecuentes de OCR en sellos y documentos antiguos.
    "autoridad": r"REGISTRO(?:DELESTADO)?CIVIL|[RG]ISTROCIVIL|JUEZDELREGISTRO|JUZGADODELREGISTRO|JUZGADODELREGISTRODELESTADOCIVIL|DIRECCIONDELREGISTRODELESTADOCIVIL|OFICIALDELREGISTROCIVIL|ENCARGADODEL(?:REGISTRO|OFICINA)DEL(?:ESTADO)?CIVIL|OFICINADELESTADOCIVIL|PODEREJECUTIVODELESTADO|DIRECTORA?GENERALDELREGISTROCIVIL|LEYDEGOBIERNODIGITAL|ESTADOLIBREYSOBERANODEPUEBLA|COMOJUEZDELREGISTRO",
    "registro": r"ENTIDADDEREGISTR[OA]|MUNICIPIODEREGISTRO|[FP]ECHADEREGISTRO|OFICIALIA|JUZGADO|NUMERODEACTA|ACTAN[OE][0-9]|LIBRO(?:NUMERO|NO|DE)?[0-9]|IBRONUMERO|FOJA|FOJAS|PARTIDA(?:NUMERO|NO)?|ASENTADA[EU]LACTA|EXISTEASENTADAELACTA|CRIP|FOLIODESISTEMA|FUEREGISTRAD[OA]|ESTADOCIVIL|INSCRIPCION(?:DEL)?ACTA|NUMERODEREGISTRO|IDENTIFICADORELECTRONICO|CODIGODEVERIFICACION|ARTICULOS?(?:848Y849|54Y59)|CODIGOCIVIL",
    "datos": r"DATOSDEL(?:APERSONA)?REGISTRAD|FECHADENACIM|LUGARDENACIM|HORADENACIM|FUEPRESENTAD|REGISTRAD[OA]NOMBRE|(?:NACIO|NACID[OA]|DIOALUZ|PRESENT[OA]ANTEELREGISTRO)(?:UN|UNA)?(?:NIN|NIF|VARON|MUJER|CRIATURA)?",
    "familia": r"DATOSDEFILIA|DATOS(?:DE|PE)LOSPADRES|NOMBREDELPADRE|NOMBREDELAMADRE|ABUELO|PROGENITOR|HIJ[OA](?:NATURAL|LEGITIM[OA])|HIJALEGITIMA|HIJOLEGITIMO|HIJONATURAL|HIJANATURAL|NACIMIENTODELANINA|NACIMIENTODELNINO|PONE[NS]?PORNOMBRE|PUSIERONPORNOMBRE|PADREYMADRE",
    "certificacion": r"IDENTIFICADORELECTRON|FIRMAELECTRONIC[AA]|ANOTACIONESMARGINALES|HOJAESPECIALPARACERTIFIC|C[EO]R[T7]IFICACION[EO]NEXTRACTO|CERTIFICOQUEENELLIBRO|COPIACERTIFICADA|C[EO]RTI?FICADODENACIM|CODIGODEVERIFICACION|FOLIODEVERIFICACION",
}
_VETOS_ACTA = re.compile(
    r"ACTA(?:DE(?:LA)?)?ASAMBLEA|NOTA[123]LAPRESENTEACTADEASAMBLEA|"
    r"ORDENDELDIA|LISTADEASISTENCIA|EVIDENCIAFOTOGRAFICA|"
    r"SOLICITUDDEINGRESOALPROGRAMA|CREDENCIALPARAVOTAR|"
    r"INSTITUTONACIONALELECTORAL|CLAVEDEELECT[O0]R|IDMEX[0-9]{5}|"
    r"CONSTANCIADELACLAVEUNICA|TELCURP|"
    r"ACTADERECONOCIMIENTO|ACTADEMATRIMONIO|ACTADEDEFUNCION|ACTADEDIVORCIO|"
    r"CEDULAPROFESIONAL|DIRECCIONGENERALDEPROFESIONES|"
    r"CONSTANCIADESITUACIONFISCAL|CEDULADEIDENTIFICACIONFISCAL|SERVICIODEADMINISTRACIONTRIBUTARIA|"
    r"ACTADE(?:LA)?CONFORMACION|RECIBODE(?:PAGO|SERVICIO|ENTREGA)|FACTURA(?:ELECTRONICA)?"
)
_TITULO_ACTA = re.compile(r"(?:A[CT]TA|AETA|EXTRAC[T7]O|PARTIDA)D[E3][NS]A[CG]IM[IL1]E[NM][T7][O0]")


def evaluar_acta(texto, codigo_registro=False):
    # Prioridad absoluta a las anclas completas de acta antes de evaluar CURP.
    # Las actas electrónicas modernas suelen imprimir la CURP del registrado.
    if es_acta_nacimiento(texto):
        return "ACTA", True
    lineas = [normalizar(t).replace(" ", "") for t in texto.splitlines() if t.strip()]
    comp = _PATRON_COMPACTO.sub("", "".join(lineas))
    cab = _PATRON_COMPACTO.sub("", "".join(lineas[:24]))
    grupos = {grupo for grupo, patron in _MARCAS_ACTA.items() if re.search(patron, comp)}
    if (_VETOS_ACTA.search(comp)
            or _es_documento_ajeno_a_acta(texto)
            or ("VOTAR" in cab and any(m in comp for m in ("SECCION", "ELECTORAL", "VIGENCIA")))
            or ("REGISTRODEPOBLACION" in cab and "RENAPO" in comp and "TRAMITEGRATUITO" in comp)):
        return "AJENO", False

    titulo = bool(_TITULO_ACTA.search(cab) or _TITULO_ACTA.search(comp[:600]))
    if not titulo:
        titulo = any(len(linea) <= 80 and any(
            contiene_tolerante(_PATRON_COMPACTO.sub("", linea), patron, 2)
            for patron in ("ACTADENACIMIENTO", "EXTRACTODENACIMIENTO", "PARTIDADENACIMIENTO")
        ) for linea in lineas[:32])
    hecho = bool(re.search(
        r"NACIM|DIOALUZ|FUEPRESENTAD[OA]|PRESENTAD[OA]ANTE(?:EL)?REGISTRO|"
        r"PONE[NS]?PORNOMBRE|HIJ[OA](?:NATURAL|LEGITIM[OA])|"
        r"DECLAR[OA]ELNACIMIENTO|COMPARECIO(?:EL)?(?:PADRE|MADRE|DECLARANTE)|"
        r"NACIMIENTODEL(?:A|O)NIN[AO]|NACIMIENTODEL[AO]MENOR",
        comp
    ))
    registro = bool(grupos & {"autoridad", "registro"})
    identidad = bool(grupos & {"datos", "familia"})
    inscripcion_antigua = (
        "autoridad" in grupos and "CARTILLANACIONALDEVACUNACION" in comp
        and "familia" in grupos and hecho
    )
    formato_filiacion = (
        "datos" in grupos and "familia" in grupos
        and re.search(r"CERTI?FICADODENACIM|DECLAROELNACIM", comp)
    )
    # Actas históricas: la narrativa puede no contener el título moderno.
    # Exigimos autoridad estatal/Registro Civil + asiento (foja/libro/partida)
    # + hecho o filiación de nacimiento para evitar falsos positivos.
    narrativa_historica = (
        bool(re.search(r"PODEREJECUTIVODELESTADO|[RG]ISTROCIVIL|OFICINADELESTADOCIVIL", comp))
        and bool(re.search(r"FOJAS?[0-9]{1,5}|IBRONUMERO[0-9]{1,5}|LIBRONUMERO[0-9]{1,5}|PARTIDANUMERO[0-9]{1,5}", comp))
        and bool(re.search(r"NACIM|HIJ[OA](?:NATURAL|LEGITIM[OA])|HIJALEGITIMA|HIJOLEGITIMO", comp))
    )
    if ((titulo and (registro or identidad))
            or (registro and identidad and hecho and len(grupos) >= 3)
            or ({"autoridad", "registro", "familia"} <= grupos and hecho)
            or inscripcion_antigua or formato_filiacion or narrativa_historica
            or (codigo_registro and bool(grupos & {"autoridad", "registro", "datos", "familia"}))):
        return "ACTA", True
    if titulo or (grupos and hecho) or (registro and identidad) or len(grupos) >= 2:
        return "REVISAR", True
    return "REVISAR", False


def imagen_acta(pagina, dpi):
    pix = pagina.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def ocr_acta(imagen, motor, dpi=200, psm=11):
    return _ocr_indra(imagen, motor)


def enderezar_acta(imagen):
    if not _TIENE_CV2:
        return imagen
    mini = imagen.copy()
    mini.thumbnail((700, 900))
    arr = _np.asarray(mini)
    bordes = _cv2.Canny(_cv2.GaussianBlur(arr, (5, 5), 0), 45, 140)
    contornos, _ = _cv2.findContours(bordes, _cv2.RETR_LIST, _cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(contornos, key=_cv2.contourArea, reverse=True)[:5]:
        if _cv2.contourArea(c) < arr.size * .40:
            break
        puntos = _cv2.approxPolyDP(c, .02 * _cv2.arcLength(c, True), True)
        if len(puntos) != 4 or not _cv2.isContourConvex(puntos):
            continue
        pts = puntos.reshape(4, 2).astype("float32")
        delta = pts[:, 0] - pts[:, 1]
        suma = pts.sum(axis=1)
        esquinas = [suma.argmin(), delta.argmax(), suma.argmax(), delta.argmin()]
        if len(set(esquinas)) != 4:
            continue
        pts = pts[esquinas] * _np.array(
            [imagen.width / mini.width, imagen.height / mini.height], dtype="float32")
        a, b, c, d = pts
        ancho = int(max(_np.linalg.norm(b - a), _np.linalg.norm(c - d)))
        alto = int(max(_np.linalg.norm(d - a), _np.linalg.norm(c - b)))
        if ancho < imagen.width * .55 or alto < imagen.height * .55:
            continue
        destino = _np.float32([[0, 0], [ancho - 1, 0],
                               [ancho - 1, alto - 1], [0, alto - 1]])
        matriz = _cv2.getPerspectiveTransform(pts, destino)
        return Image.fromarray(_cv2.warpPerspective(
            _np.asarray(imagen), matriz, (ancho, alto), borderValue=255))

    segmentos = _cv2.HoughLinesP(
        bordes, 1, _np.pi / 180, 45, minLineLength=mini.width // 5,
        maxLineGap=mini.width // 24)
    if segmentos is not None:
        angulos = []
        for x0, y0, x1, y1 in segmentos.reshape(-1, 4):
            angulo = float(_np.degrees(_np.arctan2(y1 - y0, x1 - x0)))
            angulo = (angulo + 90) % 180 - 90
            if abs(angulo) <= 15:
                angulos.append(angulo)
        if len(angulos) >= 3:
            angulo = float(_np.median(angulos))
            if abs(angulo) >= .6:
                return imagen.rotate(angulo, resample=Image.Resampling.BICUBIC,
                                     expand=True, fillcolor=255)
    return imagen


def analizar_acta(pagina, motor, estado, stop_event=None, texto_inicial=None):
    texto = pagina.get_text() if texto_inicial is None else texto_inicial
    tipo, pista = evaluar_acta(texto)
    if tipo in {"ACTA", "AJENO"}:
        return tipo, texto, "texto digital" if texto_inicial is None else "lectura inicial compartida"
    estado("OCR de actas")
    base = imagen_acta(pagina, 250)
    if base.getextrema()[0] >= 220:
        return "AJENO", "", "página sin tinta detectable"
    tipo, pista = evaluar_acta(texto := ocr_acta(base, motor, 250))
    if tipo in {"ACTA", "AJENO"}:
        return tipo, texto, "lectura inicial"

    def parado():
        return stop_event is not None and stop_event.is_set()

    # Reactivar los rescates regionales que existían en el flujo general,
    # pero no se ejecutaban desde la ruta exclusiva de ACTA.
    acumulado_regional = texto
    if not parado():
        try:
            estado("Rescate regional de encabezado y filiación")
            regional = leer_acta_por_regiones(pagina, motor)
            if regional:
                combinado = acumulado_regional + "\n" + regional
                tipo_regional, pista_regional = evaluar_acta(combinado)
                if tipo_regional == "ACTA":
                    return "ACTA", combinado, "lectura regional corroborada"
                acumulado_regional = combinado
                pista = pista or pista_regional
        except Exception:
            pass
    if not parado():
        try:
            estado("Rescate de zonas, contraste y deskew")
            zonas = leer_zonas(pagina, motor)
            if zonas:
                combinado = acumulado_regional + "\n" + zonas
                tipo_zonas, pista_zonas = evaluar_acta(combinado)
                if tipo_zonas == "ACTA":
                    return "ACTA", combinado, "lectura por zonas corroborada"
                acumulado_regional = combinado
                pista = pista or pista_zonas
        except Exception:
            pass
    texto = acumulado_regional

    codigo_registro = False
    compacto_inicial = _PATRON_COMPACTO.sub("", normalizar(texto))
    hay_pista_registral = pista or any(
        marca in compacto_inicial
        for marca in ("REGISTROCIVIL", "IDENTIFICADORELECTRON", "ENTIDADDEREGISTRO",
                      "ACTADENACIM", "NACIMIENTODE", "CURP", "OFICIALIA")
    )
    codigos_leidos = not parado() and hay_pista_registral and (_TIENE_CV2 or _TIENE_PYZBAR)
    if codigos_leidos:
        estado("Leyendo códigos de la posible acta")
        codigo_registro = any(tipo == "ACTA" for tipo, _ in codigos_pagina(pagina))
        if codigo_registro and evaluar_acta(texto, codigo_registro=True)[0] == "ACTA":
            return "ACTA", texto, "código corroborado con campos de nacimiento"

    dpi_rescate = 300
    giro_rescate = None
    acumulado = texto
    if pista and not parado():
        estado("OCR de actas a 240 DPI")
        imagen = imagen_acta(pagina, 240)
        lectura = ocr_acta(imagen, motor, 240)
        tipo, segunda_pista = evaluar_acta(lectura, codigo_registro=codigo_registro)
        pista = pista or segunda_pista
        if tipo in {"ACTA", "AJENO"}:
            return tipo, lectura, "texto disperso a 240 DPI"
        acumulado += "\n" + lectura
        if evaluar_acta(acumulado, codigo_registro=codigo_registro)[0] == "ACTA":
            return "ACTA", acumulado, "evidencia de dos lecturas"

    def probar_giros():
        giros = ((180, Image.Transpose.ROTATE_180), (90, Image.Transpose.ROTATE_90),
                 (270, Image.Transpose.ROTATE_270))
        for grados, giro in giros:
            if parado():
                break
            estado(f"Comprobando giro de {grados}°")
            rotada = base.transpose(giro)
            zona = rotada.crop((0, 0, rotada.width, int(rotada.height * .65)))
            lectura = ocr_acta(zona, motor, 200)
            tipo, pista_giro = evaluar_acta(lectura, codigo_registro=codigo_registro)
            if tipo in {"ACTA", "AJENO"} or pista_giro:
                return tipo, lectura, giro, grados
        return "REVISAR", "", None, None

    probados_giros = not pista
    if probados_giros:
        tipo, lectura, giro_rescate, grados = probar_giros()
        if tipo in {"ACTA", "AJENO"}:
            return tipo, lectura, f"lectura tras giro de {grados}°"
        if giro_rescate is not None:
            pista = True
            acumulado = lectura

    if parado():
        return "REVISAR", texto, "lectura detenida"
    estado("Rescate de acta · contraste y alineación")
    imagen = imagen_acta(pagina, dpi_rescate)
    if giro_rescate is not None:
        imagen = imagen.transpose(giro_rescate)
    for intento in range(3):
        if parado():
            break
        if intento == 0:
            contraste = ImageChops.subtract(imagen, imagen.filter(ImageFilter.BoxBlur(18)), offset=225)
            variante = ImageOps.autocontrast(contraste, cutoff=2)
        elif intento == 1:
            variante = ImageOps.autocontrast(imagen, cutoff=1)
        else:
            estado("Corrigiendo inclinación o perspectiva")
            rectificada = enderezar_acta(imagen)
            if rectificada is imagen:
                break
            variante = ImageOps.autocontrast(rectificada, cutoff=1)
        lectura = ocr_acta(variante, motor, dpi_rescate)
        tipo, nueva_pista = evaluar_acta(lectura, codigo_registro=codigo_registro)
        pista = pista or nueva_pista
        if tipo in {"ACTA", "AJENO"}:
            return tipo, lectura, "rescate de contraste y alineación"
        acumulado += "\n" + lectura
        if evaluar_acta(acumulado, codigo_registro=codigo_registro)[0] == "ACTA":
            return "ACTA", acumulado, "evidencia recuperada de varias lecturas"
    if not probados_giros and not parado():
        tipo, lectura, giro, grados = probar_giros()
        if tipo in {"ACTA", "AJENO"}:
            return tipo, lectura, f"lectura tras giro de {grados}°"
        if giro is not None:
            estado(f"Comprobando acta girada {grados}° a 300 DPI")
            lectura_completa = ocr_acta(imagen_acta(pagina, dpi_rescate).transpose(giro),
                                        motor, dpi_rescate)
            tipo, _ = evaluar_acta(lectura_completa, codigo_registro=codigo_registro)
            if tipo in {"ACTA", "AJENO"}:
                return tipo, lectura_completa, f"rescate de giro de {grados}°"
            if evaluar_acta(lectura + "\n" + lectura_completa, codigo_registro=codigo_registro)[0] == "ACTA":
                return "ACTA", lectura_completa, f"evidencia tras giro de {grados}°"
    if pista and not parado() and not codigos_leidos and (_TIENE_CV2 or _TIENE_PYZBAR):
        estado("Comprobando código del Registro Civil")
        if any(tipo == "ACTA" for tipo, _ in codigos_pagina(pagina)):
            if evaluar_acta(acumulado, codigo_registro=True)[0] == "ACTA":
                return "ACTA", acumulado, "código corroborado con OCR reforzado"
    if pista:
        return "REVISAR", acumulado, "indicios de acta sin confirmar"
    return "SIN_COINCIDENCIA", acumulado, "Sin coincidencia"


def huella_acta(pagina):
    pix = pagina.get_pixmap(dpi=96, colorspace=fitz.csGRAY, alpha=False)
    firma = hashlib.sha256(f"{pix.width}x{pix.height}".encode("ascii"))
    firma.update(pix.samples_mv)
    return firma.digest()


_PATRON_CURP_ESTRICTA = re.compile(r"(?<![A-Z0-9])[A-Z]{4}\d{6}[HM][A-Z]{5}[A-Z0-9]\d(?![A-Z0-9])")
_PATRON_CLAVE_ELECTOR = re.compile(r"(?<![A-Z0-9])[A-Z]{6}\d{8}[HM]\d{3}(?![A-Z0-9])")
_PATRON_IDMEX = re.compile(r"IDMEX(\d{9,11})")
_PATRON_ID_ELECTRONICO_ACTA = re.compile(r"(?<!\d)\d{20}(?!\d)")


def _identificadores_ine(texto):
    """Extrae identificadores únicos de credenciales para contar INE completas, no caras."""
    comp = _texto_compacto_cached(texto or "")
    encontrados = set()
    for patron, prefijo in (
        (_PATRON_CURP_ESTRICTA, "CURP"),
        (_PATRON_CLAVE_ELECTOR, "CE"),
        (_PATRON_IDMEX, "IDMEX"),
    ):
        for m in patron.finditer(comp):
            valor = m.group(1) if prefijo == "IDMEX" else m.group(0)
            if valor:
                encontrados.add((prefijo, valor))
    return encontrados


def _contar_ine_completas(identidades):
    """Cuenta identificadores que tienen evidencia de frente y reverso."""
    return sum(1 for lados in identidades.values()
               if {"frente", "reverso"}.issubset(lados))


def _clave_identidad_100(tipo, texto):
    """Devuelve una clave única solo cuando existe certeza al 100% de que el documento
    (INE, CURP o ACTA) pertenece al mismo integrante y es exactamente el mismo documento.
    Si no hay certeza al 100%, devuelve None para conservar el documento."""
    if tipo not in {"INE", "CURP", "ACTA"} or not texto:
        return None
    comp = _texto_compacto_cached(texto)
    m_curp = _PATRON_CURP_ESTRICTA.search(comp)
    curp = m_curp.group(0) if m_curp else ""

    if tipo == "CURP":
        return ("CURP", curp) if curp else None

    if tipo == "INE":
        lado = caras_ine(texto)
        if lado == "?":
            return None
        m_ce = _PATRON_CLAVE_ELECTOR.search(comp)
        if m_ce:
            return ("INE_CE", m_ce.group(0), lado)
        m_idmex = _PATRON_IDMEX.search(comp)
        if m_idmex:
            return ("INE_IDMEX", m_idmex.group(1), lado)
        if curp:
            return ("INE_CURP", curp, lado)
        return None

    if tipo == "ACTA":
        m_id = _PATRON_ID_ELECTRONICO_ACTA.search(comp)
        if m_id:
            return ("ACTA_ID", m_id.group(0))
        if curp:
            return ("ACTA_CURP", curp)
        return None

    return None


CUOTAS_POR_EXPEDIENTE = {}


def _nombre_documento_ajeno(texto):
    """Devuelve el tipo reconocible de un documento descartado como acta."""
    t = texto or ""
    comp = _texto_compacto_cached(t)[:MAX_CHARS_TOLERANTE]
    if not comp:
        return "Documento ajeno no identificado"
    if (marcas_ine_fuertes(t) or "CREDENCIALPARAVOTAR" in comp
            or "INSTITUTONACIONALELECTORAL" in comp or "IDMEX" in comp):
        return "INE"
    if es_constancia_sat(t):
        return "Constancia de Situación Fiscal"
    if es_curp_exacto(t) or "CONSTANCIADELACLAVEUNICA" in comp or "TELCURP" in comp:
        return "CURP"
    if _evidencia_cfe_independiente(t):
        return "Recibo de luz o teléfono"
    if clasificar_comprobante(t):
        return "Comprobante de domicilio o pago"
    if es_recibo_predial(t):
        return "Recibo predial"
    if es_constancia_domicilio_municipal(t):
        return "Constancia de domicilio"
    if es_cedula_profesional(t):
        return "Cédula profesional"
    if es_acta_asamblea(t) or "ACTADEASAMBLEA" in comp:
        return "Acta de asamblea"
    if re.search(r"ACTADEMATRIMONIO|MATRIMONIO", comp):
        return "Acta de matrimonio"
    if re.search(r"ACTADEDEFUNCION|DEFUNCION", comp):
        return "Acta de defunción"
    if evidencia_solicitud(t)[0]:
        return "Solicitud"
    if es_carta_compromiso(t):
        return "Carta compromiso"
    if es_expediente_tecnico_2026(t):
        return "Expediente técnico"
    if detectar_documento_programa_2026(t) is not None:
        return "Documento del programa"
    if es_cotizacion(t):
        return "Cotización"
    if "OFICIO" in comp and any(m in comp for m in ("ASUNTO", "PRESENTE", "SECRETARIA", "DIRECCION")):
        return "Oficio"
    if "REPORTEDEAVANCEFISICOFINANCIERO" in comp:
        return "Reporte de avance físico financiero"
    if "RECIBODEENTREGADEAYUDASOCIAL" in comp:
        return "Recibo de entrega de ayuda social"
    return "Documento ajeno no identificado"


def _nombre_tipo_registro(tipo):
    """Nombre breve y uniforme para el registro: solo la categoría del documento."""
    nombres = {
        "CARATULA_COBI": "Carátula COBI",
        "SOLICITUD": "Solicitud",
        "ACTA_ASAMBLEA": "Acta de asamblea",
        "INE": "INE",
        "CURP": "CURP",
        "CONSTANCIA_SAT": "Constancia de Situación Fiscal",
        "ACTA": "Acta de nacimiento",
        "ACTA_NACIMIENTO": "Acta de nacimiento",
        "VECINDAD": "Constancia de vecindad",
        "RECIBO": "Comprobante de domicilio",
        "OFICIOS": "Oficio",
        "OFICIO": "Oficio",
        "CARTA": "Carta compromiso",
        "CARATULA_PROYECTO": "Carátula de proyecto",
        "EXPEDIENTE_TECNICO": "Expediente técnico",
        "RECIBO_REP_CONC": "Recibo, reporte o acta de conclusión",
        "VIABILIDAD_TECNICA": "Viabilidad técnica",
        "REPORTE": "Reporte de avance físico financiero",
        "REPORTES": "Reporte de avance físico financiero",
        "CONCLUSION": "Acta de conclusión",
        "ACTA_CONCLUSION": "Acta de conclusión",
        "AJENO": "AJENO",
        "OTRO": "OTRO",
        "REVISAR": "REVISAR",
        "SIN_COINCIDENCIA": "Sin coincidencia",
        "VACIA": "VACÍA",
    }
    return nombres.get(tipo, str(tipo).replace("_", " ").title())


def _formatear_nota_log(tipo, nota, dudosa):
    """Evita redundancias entre el tipo clasificado y su nota descriptiva."""
    if tipo == "ACTA_NACIMIENTO":
        return ""
    if tipo == "SOLICITUD":
        return ""
    if tipo == "INE" and dudosa and not nota:
        return "  (INE dudosa)"
    if not nota:
        return ""
    nota_limpia = nota.strip()
    # La etiqueta genérica del programa no aporta información al registro.
    # Se conservan las demás notas descriptivas (caras, corroboraciones, etc.).
    if nota_limpia.casefold() == "documento del programa":
        return ""
    if nota_limpia.upper() == tipo.upper():
        return ""
    sufijo_rep = f"({tipo})"
    if nota_limpia.endswith(sufijo_rep):
        nota_limpia = nota_limpia[:-len(sufijo_rep)].strip()
    if not nota_limpia or nota_limpia.upper() == tipo.upper():
        return ""
    return f"  ({nota_limpia})"


def _categoria_revision_pagina(texto, nota, seleccion):
    """Determina la categoría destino de una página enviada a REVISAR
    según los indicios del texto/nota y los checkboxes seleccionados."""
    if not seleccion:
        return None
    if len(seleccion) == 1:
        return next(iter(seleccion))

    nota_l = (nota or "").lower()
    t = _normalizar_texto_cached(texto or "")
    comp = _texto_compacto_cached(texto or "")[:MAX_CHARS_TOLERANTE]

    # 1. Por pista explícita en la nota de análisis
    if "acta" in nota_l and "ACTA" in seleccion:
        return "ACTA"
    if ("comprobante" in nota_l or "recibo" in nota_l) and "RECIBO" in seleccion:
        return "RECIBO"
    if ("credencial" in nota_l or "ine" in nota_l) and "INE" in seleccion:
        return "INE"
    if "curp" in nota_l and "CURP" in seleccion:
        return "CURP"
    if "solicitud" in nota_l and "SOLICITUD" in seleccion:
        return "SOLICITUD"
    if "carta" in nota_l and "CARTA" in seleccion:
        return "CARTA"

    # 2. Por puntaje de indicios en el texto OCR de la página
    puntajes = {}
    if "INE" in seleccion:
        p = cuenta_coincidencias(t, MARCAS_INE_DEBILES)
        if any(k in comp for k in ("INE", "IFE", "ELECTOR", "ELECTORAL", "CREDENCIAL", "VOTAR", "IDMEX", "SECCION", "VIGENCIA", "CLAVEDEELECTOR")):
            p += 2
        if p > 0:
            puntajes["INE"] = p

    if "CURP" in seleccion:
        hits_c, pat_c = pistas_curp(t)
        p = hits_c + (2 if pat_c else 0)
        if any(k in comp for k in ("CURP", "RENAPO", "TELCURP", "GOBERNACION", "POBLACION", "SOYMEXICO", "ARCOP")):
            p += 2
        if p > 0:
            puntajes["CURP"] = p

    if "ACTA" in seleccion:
        _, pista_acta = evaluar_acta(texto or "")
        p = 3 if pista_acta else 0
        if any(k in comp for k in ("ACTADENACIMIENTO", "REGISTROCIVIL", "REGISTRODELESTADOCIVIL", "NACIMIENTO", "OFICIALIA", "FILIACION", "JUEZDELREGISTRO")):
            p += 2
        if p > 0:
            puntajes["ACTA"] = p

    if "VECINDAD" in seleccion:
        p = 0
        if any(k in comp for k in ("VECINDAD", "CONSTANCIADEDOMICILIO", "CONSTANCIADERESIDENCIA", "AYUNTAMIENTO", "AVECINDAD", "RESIDEEN", "HAGOCONSTAR", "HACERCONSTAR")):
            p += 3
        if p > 0:
            puntajes["VECINDAD"] = p

    if "RECIBO" in seleccion:
        p = cuenta_coincidencias(t, MARCAS_ESTRUCTURA_RECIBO)
        if any(k in comp for k in ("CFE", "TELMEX", "TOTALPLAY", "IZZI", "MEGACABLE", "PREDIAL", "MEDIDOR", "KWH", "TARIFA", "SERVICIO", "FACTURA", "TOTALAPAGAR", "LIMITEDEPAGO")):
            p += 2
        if p > 0:
            puntajes["RECIBO"] = p

    if "CARTA" in seleccion:
        _, ind_carta = evidencia_carta(texto or "")
        p = 3 if ind_carta else 0
        if any(k in comp for k in ("CARTACOMPROMISO", "MECOMPROMETO", "NOSCOMPROMETEMOS", "ADMINISTRARYEJERCER", "RENDIREMOSCUENTAS")):
            p += 2
        if p > 0:
            puntajes["CARTA"] = p

    if "SOLICITUD" in seleccion:
        _, ind_sol = evidencia_solicitud(texto or "")
        p = 3 if (ind_sol or indicios_solicitud_tenue(texto or "")) else 0
        if any(k in comp for k in ("SOLICITUDDEINGRESO", "INCLUIRME", "INGRESARALPROGRAMA", "ASUNTO")):
            p += 2
        if p > 0:
            puntajes["SOLICITUD"] = p

    if puntajes:
        return max(puntajes.items(), key=lambda kv: kv[1])[0]

    if "CARATULA_COBI" in seleccion:
        if any(k in comp for k in ("CARATULA", "COBI", "MESADIRECTIVA", "COMITEPARAELBIENESTAR")):
            puntajes["CARATULA_COBI"] = 3
    if "ACTA_ASAMBLEA" in seleccion:
        if any(k in comp for k in ("ACTADECONFORMACION", "ASAMBLEAGENERAL", "ORDENDELDIA", "COBI")):
            puntajes["ACTA_ASAMBLEA"] = 3
    if "OFICIOS" in seleccion:
        if any(k in comp for k in ("OFICIO", "MEMORANDUM", "VALIDACIONDEPROYECTO", "APROBACIONDEPROYECTO")):
            puntajes["OFICIOS"] = 3
    if "CARATULA_PROYECTO" in seleccion:
        if any(k in comp for k in ("CARATULADEDATOSGENERALES", "DATOSDELPROYECTO", "MONTO")):
            puntajes["CARATULA_PROYECTO"] = 3
    if "EXPEDIENTE_TECNICO" in seleccion:
        if any(k in comp for k in ("PRESUPUESTO", "GENERADORES", "CROQUIS", "CALENDARIO", "MICRORREGION")):
            puntajes["EXPEDIENTE_TECNICO"] = 3
    if "RECIBO_REP_CONC" in seleccion:
        if any(k in comp for k in ("RECIBODEENTREGA", "AVANCEFISICOFINANCIERO", "ACTADECONCLUSION")):
            puntajes["RECIBO_REP_CONC"] = 3

    if puntajes:
        return max(puntajes.items(), key=lambda kv: kv[1])[0]

    # 3. Respaldo determinista si la hoja estaba ilegible/sin indicios claros
    for orden in ("INE", "CURP", "RECIBO", "ACTA", "VECINDAD", "CARTA", "SOLICITUD",
                  "CARATULA_COBI", "ACTA_ASAMBLEA", "OFICIOS", "CARATULA_PROYECTO",
                  "EXPEDIENTE_TECNICO", "RECIBO_REP_CONC"):
        if orden in seleccion:
            return orden
    return next(iter(seleccion))


def procesar_un_pdf(origen, destino, motor, log, seleccion=SELECCION_INICIAL,
                    stop_event=None, diagnostico=False, estadisticas=None,
                    prefijo_normalizado=False, separar_carpetas=False,
                    tipos_separados=None,
                    pausa_event=None, n_workers=N_CORES_DEFECTO, estado=lambda *args: None):
    _CACHE_CODIGOS.clear()
    _normalizar_texto_cached.cache_clear()
    _texto_compacto_cached.cache_clear()

    hojas = {tipo: [] for tipo in TIPOS if tipo in seleccion}
    ine_dudosas = []
    ine_identidades = {}
    ine_paginas_sin_identificador = []
    cuotas = {tipo: limite for tipo, limite in CUOTAS_POR_EXPEDIENTE.items() if tipo in seleccion}
    corte_por_cuotas = bool(cuotas) and seleccion <= cuotas.keys() and "CARTA" not in seleccion
    mejor_carta = None
    ultima_pagina_cuota = None
    ampliacion = seleccion - TIPOS_ORIGINALES - {"ACTA"}
    clasificar_ampliacion = seleccion != {"ACTA"} and (ampliacion or "ACTA" in seleccion)
    documentos_identificados_100 = {}
    duplicados_omitidos = []
    actas_duplicadas = []
    actas_por_revisar = []
    recibos = {tipo: [] for tipo in PROVEEDORES}
    revision_por_tipo = {tipo: [] for tipo in TIPOS if tipo in seleccion}
    corte = False

    with fitz.open(origen) as tmp_doc:
        n_paginas = len(tmp_doc)

    stop_cuota = threading.Event()

    class _StopCombinado:
        def is_set(self):
            return stop_cuota.is_set() or (stop_event is not None and stop_event.is_set())

    stop_combinado = _StopCombinado()
    paginas = _analizar_paginas_por_orden(
        origen, n_paginas, diagnostico, stop_combinado, pausa_event, n_workers,
        motor, seleccion, estado)
    with fitz.open(origen) as doc:
        with closing(paginas):
            for i, resultado in paginas:
                if stop_event is not None and stop_event.is_set():
                    corte = True
                    if resultado is None or resultado["tipo"] not in {"ACTA", "SOLICITUD", "CARTA"}:
                        continue
                if pausa_event is not None:
                    while pausa_event.is_set() and not (
                            stop_event is not None and stop_event.is_set()):
                        time.sleep(0.15)
                    if stop_event is not None and stop_event.is_set():
                        corte = True
                if resultado is None:
                    continue

                pagina = doc[i]
                tipo, texto = resultado["tipo"], resultado["texto"]
                if "ACTA" in seleccion and (resultado.get("acta_pendiente") or tipo == "REVISAR"):
                    actas_por_revisar.append(i)

                if clasificar_ampliacion and tipo not in {"ACTA", "CARTA"} and tipo not in PROVEEDORES:
                    legado_ine_firme = (
                        tipo == "INE"
                        and not es_curp_exacto(texto)
                        and not es_acta_nacimiento(texto)
                        and not resultado["nota"].startswith(
                            ("mucho texto", "poco texto", "forma intermedia"))
                        and (resultado["nota"].startswith("caras:")
                             or "código corroborado" in resultado["nota"]
                             or "detectado" in resultado["nota"]
                             or "bloques QR INE" in resultado["nota"]
                             or marcas_ine_fuertes(texto))
                    )
                    legado_descartado = tipo in {"ACTA_NACIMIENTO", "RECIBO_CFE_TELMEX"}
                    if "RECIBO" in ampliacion and tipo in {
                            "CONSTANCIA_SAT", "VACIA"}:
                        texto_ticket = texto if es_ticket_pago_cfe(texto) else leer_ocr(pagina, motor)
                        if not es_ticket_pago_cfe(texto_ticket):
                            texto_ticket = leer_ticket_cfe(pagina, motor)
                        if es_ticket_pago_cfe(texto_ticket):
                            tipo, texto = "RECIBO", texto_ticket
                    elif (legado_descartado
                          or (tipo == "INE" and not legado_ine_firme)
                          or tipo in {"OTRO", "REVISAR", "VACIA"}
                          or ("ACTA" in seleccion and tipo not in {"SOLICITUD", "CURP"} and not legado_ine_firme)):
                        adicional = clasificar(texto)
                        if adicional == "REVISAR" and (stop_event is None or not stop_event.is_set()):
                            estado(i + 1, n_paginas, "Lectura adicional de otros documentos")
                            adicional, texto_releido = identificar(pagina, motor)
                            if adicional != "REVISAR":
                                texto = texto_releido
                        if adicional in {"COTIZACION", "CEDULA_PROFESIONAL"}:
                            tipo = adicional
                        elif (adicional in ampliacion and adicional != "CARTA"
                              or ("RECIBO" in ampliacion and adicional in PROVEEDORES)
                              or (adicional == "ACTA" and "ACTA" in seleccion)):
                            tipo = adicional
                        elif adicional == "REVISAR" and not legado_ine_firme and tipo == "INE":
                            tipo = "REVISAR"

                # Mapeo de rubros institucionales del programa 2026 según checkboxes activos
                if tipo == "CARATULA_PROYECTO":
                    if "CARATULA_COBI" in seleccion and "CARATULA_PROYECTO" not in seleccion:
                        tipo = "CARATULA_COBI"
                    elif "CARATULA_COBI" in seleccion and "CARATULA_PROYECTO" in seleccion:
                        comp_car = _texto_compacto_cached(texto)
                        if "COBI" in comp_car or "COMITEPARAELBIENESTAR" in comp_car:
                            tipo = "CARATULA_COBI"
                elif tipo in {"ACTA_CONFORMACION", "LISTA_ASISTENCIA",
                              "FORMATO_OBSERVACIONES", "EVIDENCIA_FOTOGRAFICA"} and "ACTA_ASAMBLEA" in seleccion:
                    tipo = "ACTA_ASAMBLEA"
                elif tipo in {"MICROLOCALIZACION_PROYECTO", "MACROLOCALIZACION_PROYECTO",
                              "CROQUIS_PROYECTO", "PRESUPUESTO_DETALLADO",
                              "NUMEROS_GENERADORES", "CALENDARIO_EJECUCION"} and "EXPEDIENTE_TECNICO" in seleccion:
                    tipo = "EXPEDIENTE_TECNICO"
                elif tipo in {"OFICIO_MEMORANDUM", "VALIDACION_PROYECTO", "OFICIO_APROBACION"} and "OFICIOS" in seleccion:
                    tipo = "OFICIOS"
                elif tipo in {"PRESUPUESTO_DETALLADO", "NUMEROS_GENERADORES", "CROQUIS_PROYECTO", "CALENDARIO_EJECUCION"} and "EXPEDIENTE_TECNICO" in seleccion:
                    tipo = "EXPEDIENTE_TECNICO"
                elif tipo in {"RECIBO_AYUDA_SOCIAL", "REPORTE_AVANCE", "ACTA_CONCLUSION"} and "RECIBO_REP_CONC" in seleccion:
                    tipo = "RECIBO_REP_CONC"

                # Si la constancia de domicilio municipal se detectó como RECIBO_DOMICILIO,
                # redirigirla a VECINDAD si el usuario pidió constancias de vecindad y no comprobantes,
                # o mantenerla en RECIBO (COMPROBANTES) como comprobante de domicilio válido.
                if tipo == "RECIBO_DOMICILIO" and "RECIBO" not in seleccion and "VECINDAD" in seleccion:
                    tipo = "VECINDAD"

                if tipo == "INE" and "INE" in seleccion:
                    ids_ine = _identificadores_ine(texto)
                    lado_ine = caras_ine(texto)
                    lados = ({"frente", "reverso"} if lado_ine == "frente+reverso"
                             else {lado_ine} if lado_ine in {"frente", "reverso"} else set())
                    if ids_ine:
                        for identidad in ids_ine:
                            ine_identidades.setdefault(identidad, set()).update(lados)
                    else:
                        ine_paginas_sin_identificador.append(i)

                if estadisticas is not None:
                    estadisticas[tipo] += 1

                nota = resultado.get("nota", "") if tipo == resultado["tipo"] else ""
                etiqueta_nota = _formatear_nota_log(tipo, nota, resultado.get("dudosa", False))
                nombre_registro = (
                    _nombre_documento_ajeno(texto) if tipo == "AJENO"
                    else _nombre_tipo_registro(tipo)
                )
                log(f"      · Pag. {i+1:>3}/{len(doc)}  →  {nombre_registro}")

                if tipo in {"INE", "CURP", "ACTA"} and tipo in seleccion:
                    clave_100 = _clave_identidad_100(tipo, texto)
                    if clave_100 is not None:
                        if clave_100 in documentos_identificados_100:
                            orig_idx = documentos_identificados_100[clave_100]
                            duplicados_omitidos.append((tipo, i, orig_idx))
                            if tipo == "ACTA":
                                actas_duplicadas.append((i, orig_idx))
                            log(f"          ↺ Duplicado confirmado al 100% ({tipo}) omitido: pág. {i+1} = pág. {orig_idx+1}")
                            continue
                        documentos_identificados_100[clave_100] = i

                if tipo == "CARTA":
                    if "CARTA" in hojas:
                        hojas["CARTA"].append(i)
                    continue
                if tipo in cuotas:
                    if len(hojas[tipo]) < cuotas[tipo]:
                        hojas[tipo].append(i)
                    if corte_por_cuotas and all(len(hojas[t]) >= limite for t, limite in cuotas.items()):
                        ultima_pagina_cuota = i + 1
                        stop_cuota.set()
                        if ultima_pagina_cuota < n_paginas:
                            estado(ultima_pagina_cuota, n_paginas, "Cuotas completas · cerrando expediente")
                        break
                    continue
                if tipo in PROVEEDORES and "RECIBO" in seleccion:
                    recibos[tipo].append(i)
                elif tipo == "REVISAR":
                    cat_rev = _categoria_revision_pagina(texto, nota, seleccion)
                    if cat_rev in revision_por_tipo:
                        revision_por_tipo[cat_rev].append(i)
                elif tipo in hojas:
                    hojas[tipo].append(i)
                    if tipo == "INE" and resultado["dudosa"]:
                        ine_dudosas.append(i)

        if "CURP" in hojas:
            if hojas["CURP"]:
                log(f"      ✓ {len(hojas['CURP'])} CURP extraída(s)" + (" (corte temprano al completar cuota)" if ultima_pagina_cuota is not None and len(hojas["CURP"]) >= CURP_ESPERADAS else ""))
            else:
                log("      · Sin CURP")

        if "RECIBO" in hojas:
            hojas["RECIBO"] = sorted(i for indices in recibos.values() for i in indices)
        nombre = crear_nombre_salida(origen, prefijo_normalizado)
        salidas = []
        if tipos_separados is not None:
            separados_set = frozenset(tipos_separados) & frozenset(hojas.keys())
        elif separar_carpetas:
            separados_set = frozenset(hojas.keys())
        else:
            separados_set = frozenset()

        # 1. Categorías marcadas para ir en carpeta separada
        # Solo se crean carpetas cuando existen documentos de ese tipo (0 = no crear carpeta)
        for tipo, indices in hojas.items():
            if tipo not in separados_set or not indices:
                continue
            carpeta = destino / CARPETAS[tipo]
            # INE, CURP, Actas de nacimiento y Comprobantes de domicilio se ordenan por expediente:
            # menos de 5 páginas (MENOS_DE_5) o más de 5 páginas (MAS_DE_5).
            # Exactamente 5 permanece directamente dentro de la carpeta de categoría.
            if tipo in {"INE", "CURP", "ACTA", "RECIBO"}:
                cantidad = len(indices)
                if cantidad < 5:
                    carpeta /= "MENOS_DE_5"
                elif cantidad > 5:
                    carpeta /= "MAS_DE_5"
            carpeta.mkdir(parents=True, exist_ok=True)
            salidas.append((indices, carpeta, tipo))

        # 2. Categorías marcadas para ir juntas en un solo PDF,
        # ordenadas por bloque de categoría sin mezclar hojas
        tipos_juntos = [t for t in hojas.keys() if t not in separados_set]
        if tipos_juntos:
            orden_categorias = (
                "CARATULA_COBI", "SOLICITUD", "ACTA_ASAMBLEA", "INE", "CURP",
                "ACTA", "RECIBO", "VECINDAD", "OFICIOS", "CARTA",
                "CARATULA_PROYECTO", "EXPEDIENTE_TECNICO", "RECIBO_REP_CONC",
            )
            juntas = []
            vistas_juntas = set()
            for cat in orden_categorias:
                if cat in separados_set:
                    continue
                for i in hojas.get(cat, []):
                    if i not in vistas_juntas:
                        juntas.append(i)
                        vistas_juntas.add(i)
            for cat in tipos_juntos:
                for i in hojas.get(cat, []):
                    if i not in vistas_juntas:
                        juntas.append(i)
                        vistas_juntas.add(i)
            if juntas:
                salidas.append((juntas, destino, None))

        # Los documentos confirmados conservan únicamente el nombre base del expediente.
        # La categoría ya queda identificada por la carpeta donde se guardan.
        # Los sufijos de categoría se reservan exclusivamente para los archivos REVISAR.
        for indices, carpeta, tipo_salida in salidas:
            estado(None, n_paginas, "Guardando páginas confirmadas")
            ruta_salida = _ruta_salida_unica(carpeta, nombre)
            guardar_paginas(doc, indices, ruta_salida, origen)

        # Cada página pendiente se guarda en la subcarpeta REVISAR dentro de
        # su respectiva carpeta de categoría solo si existen páginas dudosas.
        revision_total = sorted({p for pags in revision_por_tipo.values() for p in pags})
        sufijos_revision = {
            "CARATULA_COBI": "CARATULA_COBI",
            "SOLICITUD": "SOLICITUD",
            "ACTA_ASAMBLEA": "ACTA_ASAMBLEA",
            "INE": "INE",
            "CURP": "CURP",
            "ACTA": "ACTA",
            "VECINDAD": "CONSTANCIAS",
            "RECIBO": "COMPROBANTES",
            "OFICIOS": "OFICIOS",
            "CARTA": "CARTA",
            "CARATULA_PROYECTO": "CARATULA_PROYECTO",
            "EXPEDIENTE_TECNICO": "EXPEDIENTE_TECNICO",
            "RECIBO_REP_CONC": "RECIBO_REPORTES_CONCLUSION",
        }
        base_dudoso = Path(nombre).stem
        for tipo_rev, pags_rev in revision_por_tipo.items():
            if not pags_rev:
                continue
            carpeta_cat = Path(destino) / CARPETAS[tipo_rev]
            carpeta_revision = carpeta_cat / "REVISAR"
            carpeta_revision.mkdir(parents=True, exist_ok=True)
            sufijo_rev = sufijos_revision.get(tipo_rev, tipo_rev)
            nombre_revision = f"{base_dudoso}_{sufijo_rev}.pdf"
            ruta_revision = _ruta_salida_unica(carpeta_revision, nombre_revision)
            guardar_paginas(doc, sorted(set(pags_rev)), ruta_revision, origen)
            log(f"      · Páginas pendientes guardadas en {CARPETAS[tipo_rev]}/REVISAR: {ruta_revision.name}")

    detalle = f"      Resumen {origen.name} | " + " | ".join(
        f"{TIPOS[t]}: {len(p)}" for t, p in hojas.items())
    if "RECIBO" in hojas:
        detalle += " | " + " | ".join(
            f"{PROVEEDORES[t]}: {numeros_paginas(p)}" for t, p in recibos.items())
    detalle += f" | Revisar páginas: {numeros_paginas(revision_total)}"
    for tipo_rev, pags_rev in revision_por_tipo.items():
        if pags_rev:
            detalle += f" | Revisar {CARPETAS[tipo_rev]}: {numeros_paginas(sorted(set(pags_rev)))}"
    for tipo, limite in cuotas.items():
        faltan = limite - len(hojas[tipo])
        if faltan:
            detalle += f" | {TIPOS[tipo]} faltantes para llegar a {limite}: {faltan}"
    if ultima_pagina_cuota is not None and ultima_pagina_cuota < n_paginas:
        detalle += f" | Cuotas completas en página {ultima_pagina_cuota}/{n_paginas}"
    if "ACTA" in hojas:
        faltan = max(0, ACTAS_MINIMAS - len(hojas["ACTA"]))
        detalle += f" | Páginas de actas: {numeros_paginas(hojas['ACTA'])}"
        if faltan:
            detalle += f" | Actas faltantes para el mínimo de {ACTAS_MINIMAS}: {faltan}"
        if actas_por_revisar:
            detalle += f" | Páginas pendientes de confirmar como acta: {numeros_paginas(actas_por_revisar)}"
        if actas_duplicadas:
            detalle += " | Actas repetidas (página → original): " + ", ".join(
                f"{i+1} → {original+1}" for i, original in actas_duplicadas)
    if duplicados_omitidos:
        detalle += " | Duplicados 100% omitidos: " + ", ".join(
            f"{t} pág.{i+1}→{orig+1}" for t, i, orig in duplicados_omitidos)
    if ine_dudosas:
        detalle += f" | INE dudosas: {numeros_paginas(ine_dudosas)}"
    if "INE" in seleccion:
        completas = _contar_ine_completas(ine_identidades)
        sin_pareja = sum(
            1 for lados in ine_identidades.values()
            if not {"frente", "reverso"}.issubset(lados)
        )
        detalle += f" | INE completas únicas (identificador con frente y reverso): {completas}"
        if sin_pareja or ine_paginas_sin_identificador:
            detalle += f" | Identificadores INE sin pareja: {sin_pareja}"
            detalle += f" | Páginas INE sin identificador legible: {numeros_paginas(ine_paginas_sin_identificador)}"
    if corte or (stop_event is not None and stop_event.is_set()):
        detalle += " | Lectura parcial"
    # Presentar el resumen como una lista vertical en la ventana de registro.
    detalle = detalle.replace(" | ", "\n").lstrip()
    return {t: len(p) for t, p in hojas.items()}, detalle


def numeros_paginas(indices):
    return ", ".join(str(i + 1) for i in indices) or "—"


def reportar_cantidades(destino, seleccion, resultados):
    for tipo in TIPOS:
        if tipo not in seleccion:
            continue
        carpeta = destino / CARPETAS[tipo]
        if not carpeta.exists():
            continue
        grupos = {}
        errores = []
        for nombre, conteos in resultados:
            if conteos is None:
                errores.append(nombre)
            else:
                grupos.setdefault(conteos[tipo], []).append(nombre)
        with (carpeta / "REPORTE_POR_CANTIDAD.txt").open("w", encoding="utf-8-sig") as informe:
            informe.write(TIPOS[tipo] + "\n")
            for cantidad, nombres in sorted(grupos.items()):
                informe.write(f"\n{cantidad} página(s) | {len(nombres)} expediente(s)\n")
                informe.writelines(f"  {nombre}\n" for nombre in nombres)
            if errores:
                informe.write("\nExpedientes con error\n")
                informe.writelines(f"  {nombre}\n" for nombre in errores)


def clave_archivo(nombre):
    nombre = re.sub(r"\.pdf$", "", nombre.strip(), flags=re.I)
    return re.sub(r"[\s/\_.\-‐‑–—]+", "", nombre).upper()


def leer_listado(texto):
    folios = {}
    for valor in re.split(r"[\r\n\t|]+", texto):
        valor = valor.strip().rstrip("\\").strip().strip('"')
        clave = clave_archivo(valor)
        if clave and any(c.isalnum() for c in clave) and clave not in {
                "FOLIO", "FOLIOS", "EXPEDIENTE", "ARCHIVO", "NOMBREDEARCHIVO"}:
            folios.setdefault(clave, valor)
    return folios


def filtrar_archivos(archivos, folios):
    indice = {}
    exactos = {}
    for pdf in archivos:
        exactos.setdefault(pdf.stem.casefold(), []).append(pdf)
        claves = {clave_archivo(pdf.stem)}
        if any(c.isalnum() for c in pdf.stem):
            claves.add(clave_archivo(crear_nombre_salida(pdf)))
        for clave in claves:
            indice.setdefault(clave, []).append(pdf)
    elegidos = []
    vistos = set()
    notas = [f"Folios únicos solicitados: {len(folios)}"]
    for clave, nombre in folios.items():
        literal = re.sub(r"\.pdf$", "", nombre.strip(), flags=re.I).casefold()
        candidatos = exactos.get(literal, [])
        if not candidatos:
            normalizada = clave_archivo(crear_nombre_salida(literal + ".pdf"))
            candidatos = list(dict.fromkeys(indice.get(clave, []) + indice.get(normalizada, [])))
        if len(candidatos) == 1:
            pdf = candidatos[0]
            if pdf not in vistos:
                elegidos.append(pdf)
                vistos.add(pdf)
        elif candidatos:
            notas.append(f"AMBIGUO: {nombre} -> " + ", ".join(p.name for p in candidatos))
        else:
            notas.append(f"NO ENCONTRADO: {nombre}")
    notas.insert(1, f"PDF encontrados para procesar: {len(elegidos)}")
    return elegidos, "\n".join(notas)


def folios_columna(hoja, columna):
    folios = {}
    for (valor,) in hoja.iter_rows(min_col=columna, max_col=columna, values_only=True):
        if isinstance(valor, str):
            folios.update(leer_listado(valor))
    return folios


def instalar_menu_contextual_global(ventana):
    """Agrega menú contextual de edición a los campos de texto de toda la app."""
    menu = tk.Menu(ventana, tearoff=0)
    def widget_editable(widget):
        return isinstance(widget, (tk.Entry, tk.Text, tk.Spinbox,
                                   ttk.Entry, ttk.Combobox, ttk.Spinbox))

    def estado(widget):
        try:
            return str(widget.cget("state")).lower()
        except Exception:
            return "normal"

    def tiene_seleccion(widget):
        try:
            if isinstance(widget, tk.Text):
                return bool(widget.tag_ranges("sel"))
            return bool(widget.selection_present())
        except Exception:
            return False

    def seleccionar_todo(widget):
        try:
            if isinstance(widget, tk.Text):
                widget.tag_add("sel", "1.0", "end-1c")
                widget.mark_set("insert", "end-1c")
            else:
                widget.selection_range(0, "end")
                widget.icursor("end")
            widget.focus_set()
        except Exception:
            pass

    def copiar(widget):
        try:
            if tiene_seleccion(widget):
                if isinstance(widget, tk.Text):
                    contenido = widget.get("sel.first", "sel.last")
                else:
                    contenido = widget.selection_get()
                widget.clipboard_clear()
                widget.clipboard_append(contenido)
        except Exception:
            pass

    def cortar(widget):
        if estado(widget) in ("disabled", "readonly"):
            return
        copiar(widget)
        try:
            if isinstance(widget, tk.Text):
                if tiene_seleccion(widget):
                    widget.delete("sel.first", "sel.last")
            elif tiene_seleccion(widget):
                widget.delete("sel.first", "sel.last")
        except Exception:
            pass

    def pegar(widget):
        if estado(widget) in ("disabled", "readonly"):
            return
        try:
            contenido = widget.clipboard_get()
            if isinstance(widget, tk.Text):
                if tiene_seleccion(widget):
                    widget.delete("sel.first", "sel.last")
                widget.insert("insert", contenido)
            else:
                if tiene_seleccion(widget):
                    widget.delete("sel.first", "sel.last")
                widget.insert("insert", contenido)
        except Exception:
            pass

    def eliminar(widget):
        if estado(widget) in ("disabled", "readonly"):
            return
        try:
            if isinstance(widget, tk.Text):
                if tiene_seleccion(widget):
                    widget.delete("sel.first", "sel.last")
            elif tiene_seleccion(widget):
                widget.delete("sel.first", "sel.last")
        except Exception:
            pass

    def deshacer(widget):
        try:
            widget.edit_undo()
        except Exception:
            pass

    def rehacer(widget):
        try:
            widget.edit_redo()
        except Exception:
            pass

    def mostrar(event):
        widget = event.widget
        if not widget_editable(widget):
            return
        try:
            widget.focus_set()
            # Si el clic no cae dentro de la selección actual, coloca allí el cursor.
            if isinstance(widget, tk.Text):
                indice = widget.index(f"@{event.x},{event.y}")
                dentro = False
                if tiene_seleccion(widget):
                    inicio, fin = widget.index("sel.first"), widget.index("sel.last")
                    dentro = widget.compare(indice, ">=", inicio) and widget.compare(indice, "<=", fin)
                if not dentro:
                    widget.tag_remove("sel", "1.0", "end")
                    widget.mark_set("insert", indice)
            else:
                try:
                    indice = widget.index(f"@{event.x}")
                    dentro = tiene_seleccion(widget) and widget.index("sel.first") <= indice <= widget.index("sel.last")
                    if not dentro:
                        widget.selection_clear()
                        widget.icursor(indice)
                except Exception:
                    pass

            menu.delete(0, "end")
            solo_lectura = estado(widget) in ("disabled", "readonly")
            seleccionado = tiene_seleccion(widget)
            menu.add_command(label="Cortar", command=lambda w=widget: cortar(w),
                             state="normal" if seleccionado and not solo_lectura else "disabled")
            menu.add_command(label="Copiar", command=lambda w=widget: copiar(w),
                             state="normal" if seleccionado else "disabled")
            menu.add_command(label="Pegar", command=lambda w=widget: pegar(w),
                             state="normal" if not solo_lectura else "disabled")
            menu.add_command(label="Eliminar", command=lambda w=widget: eliminar(w),
                             state="normal" if seleccionado and not solo_lectura else "disabled")
            menu.add_separator()
            menu.add_command(label="Seleccionar todo", command=lambda w=widget: seleccionar_todo(w))
            if isinstance(widget, tk.Text):
                menu.add_separator()
                menu.add_command(label="Deshacer", command=lambda w=widget: deshacer(w))
                menu.add_command(label="Rehacer", command=lambda w=widget: rehacer(w))
            menu.tk_popup(event.x_root, event.y_root)
        except Exception:
            pass
        finally:
            try:
                menu.grab_release()
            except Exception:
                pass
        return "break"

    # bind_all cubre también las ventanas Toplevel creadas posteriormente.
    ventana.bind_all("<Button-3>", mostrar, add="+")


def crear_carpeta_salida_fecha(ruta_base, momento=None):
    """Crea la carpeta propia de esta categoría con fecha/hora en la ruta base."""
    ruta_base = Path(ruta_base)
    momento = momento or datetime.now()
    nombre_base = NOMBRE_CARPETA_SALIDA
    patron_fecha = r"^" + re.escape(nombre_base) + r"(?: \d{2} \d{2} \d{2} \d{2}-\d{2} [AP]M(?: \(\d+\))?)?$"
    if not re.match(patron_fecha, ruta_base.name, re.IGNORECASE):
        ruta_base = ruta_base / nombre_base
    nombre_base = re.sub(r" \d{2} \d{2} \d{2} \d{2}-\d{2} [AP]M(?: \(\d+\))?$", "", ruta_base.name)
    sello = momento.strftime("%d %m %y %I-%M %p")
    candidata = ruta_base.with_name(f"{nombre_base} {sello}")
    numero = 2
    while candidata.exists():
        candidata = ruta_base.with_name(f"{nombre_base} {sello} ({numero})")
        numero += 1
    candidata.mkdir(parents=True, exist_ok=False)
    return candidata


class App:

    def __init__(self, ventana):
        self.ventana = ventana
        instalar_menu_contextual_global(self.ventana)
        self.ventana.title(f"CLASIFICADOR ACTAS DE NACIMIENTO v{VERSION}")
        self.ventana.configure(bg=COLOR_FONDO)
        self.ventana.geometry("745x630")
        self.ventana.minsize(605, 518)

        self.carpeta_origen = None
        self.carpeta_salida = None
        self.procesando = False
        self.cola = queue.Queue()
        self.debug = tk.BooleanVar(value=False)
        self.incluir_subcarpetas = tk.BooleanVar(value=False)
        self.detener = threading.Event()
        self.pausa = threading.Event()

        # Ícono institucional manos-corazón guinda embebido en Base64 (sin archivos externos)
        self._logo_b64 = (
            "iVBORw0KGgoAAAANSUhEUgAAANMAAADLCAYAAAD0gqYvAAAACXBIWXMAAA7EAAAOxAGVKw4bAAAF"
            "zGlUWHRYTUw6Y29tLmFkb2JlLnhtcAAAAAAAPD94cGFja2V0IGJlZ2luPSLvu78iIGlkPSJXNU0w"
            "TXBDZWhpSHpyZVN6TlRjemtjOWQiPz4gPHg6eG1wbWV0YSB4bWxuczp4PSJhZG9iZTpuczptZXRh"
            "LyIgeDp4bXB0az0iQWRvYmUgWE1QIENvcmUgMTAuMC1jMDAwIDI1LkcuZDIwZTQ2NiwgMjAyNS8x"
            "Mi8wOC0yMDo1MDoyMSAgICAgICAgIj4gPHJkZjpSREYgeG1sbnM6cmRmPSJodHRwOi8vd3d3Lncz"
            "Lm9yZy8xOTk5LzAyLzIyLXJkZi1zeW50YXgtbnMjIj4gPHJkZjpEZXNjcmlwdGlvbiByZGY6YWJv"
            "dXQ9IiIgeG1sbnM6eG1wPSJodHRwOi8vbnMuYWRvYmUuY29tL3hhcC8xLjAvIiB4bWxuczpkYz0i"
            "aHR0cDovL3B1cmwub3JnL2RjL2VsZW1lbnRzLzEuMS8iIHhtbG5zOnBob3Rvc2hvcD0iaHR0cDov"
            "L25zLmFkb2JlLmNvbS9waG90b3Nob3AvMS4wLyIgeG1sbnM6eG1wTU09Imh0dHA6Ly9ucy5hZG9i"
            "ZS5jb20veGFwLzEuMC9tbS8iIHhtbG5zOnN0RXZ0PSJodHRwOi8vbnMuYWRvYmUuY29tL3hhcC8x"
            "LjAvc1R5cGUvUmVzb3VyY2VFdmVudCMiIHhtcDpDcmVhdG9yVG9vbD0iQWRvYmUgUGhvdG9zaG9w"
            "IDI3LjcgKFdpbmRvd3MpIiB4bXA6Q3JlYXRlRGF0ZT0iMjAyNi0xMC0yMVQxMDowNjoxNS0wNjow"
            "MCIgeG1wOk1vZGlmeURhdGU9IjIwMjYtMTAtMjJUMTA6MjU6MDQtMDY6MDAiIHhtcDpNZXRhZGF0"
            "YURhdGU9IjIwMjYtMTAtMjJUMTA6MjU6MDQtMDY6MDAiIGRjOmZvcm1hdD0iaW1hZ2UvcG5nIiBw"
            "aG90b3Nob3A6Q29sb3JNb2RlPSIzIiB4bXBNTTpJbnN0YW5jZUlEPSJ4bXAuaWlkOjlhM2M3MTQ4"
            "LTYzZjgtZTk0ZC05ZTA4LTlkNTE4YWQzYjcxYyIgeG1wTU06RG9jdW1lbnRJRD0iYWRvYmU6ZG9j"
            "aWQ6cGhvdG9zaG9wOmVmN2E5OGY5LWI2NDAtZWU0MS1iODIzLTM4MzM1NDY2ZDJjMyIgeG1wTU06"
            "T3JpZ2luYWxEb2N1bWVudElEPSJ4bXAuZGlkOmNmYWUxYjIyLTQ4MDgtN2Q0MC04MTVkLWU2YzVm"
            "OTAzOTIyNCI+IDx4bXBNTTpIaXN0b3J5PiA8cmRmOlNlcT4gPHJkZjpsaSBzdEV2dDphY3Rpb249"
            "ImNyZWF0ZWQiIHN0RXZ0Omluc3RhbmNlSUQ9InhtcC5paWQ6Y2ZhZTFiMjItNDgwOC03ZDQwLTgx"
            "NWQtZTZjNWY5MDM5MjI0IiBzdEV2dDp3aGVuPSIyMDI2LTEwLTIxVDEwOjA2OjE1LTA2OjAwIiBz"
            "dEV2dDpzb2Z0d2FyZUFnZW50PSJBZG9iZSBQaG90b3Nob3AgMjcuNyAoV2luZG93cykiLz4gPHJk"
            "ZjpsaSBzdEV2dDphY3Rpb249InNhdmVkIiBzdEV2dDppbnN0YW5jZUlEPSJ4bXAuaWlkOjlhM2M3"
            "MTQ4LTYzZjgtZTk0ZC05ZTA4LTlkNTE4YWQzYjcxYyIgc3RFdnQ6d2hlbj0iMjAyNi0xMC0yMlQx"
            "MDoyNTowNC0wNjowMCIgc3RFdnQ6c29mdHdhcmVBZ2VudD0iQWRvYmUgUGhvdG9zaG9wIDI3Ljcg"
            "KFdpbmRvd3MpIiBzdEV2dDpjaGFuZ2VkPSIvIi8+IDwvcmRmOlNlcT4gPC94bXBNTTpIaXN0b3J5"
            "PiA8L3JkZjpEZXNjcmlwdGlvbj4gPC9yZGY6UkRGPiA8L3g6eG1wbWV0YT4gPD94cGFja2V0IGVu"
            "ZD0iciI/PpqkbuMAAAjrSURBVHic7Z1Lktw4DAXLHbOak8yRdEQeySeZrSd6MeFPdFeXpAfiAchc"
            "OmwXCTAJSqKobz9+/HgAwH3eBP8HACATgA5kAhCBTAAikAlABDIBiEAmABHIBCACmQBEIBOACGQC"
            "EIFMACKQCUAEMgGIQCYAEcgEIAKZAEQgE4AIZAIQgUwAIpAJQAQyAYhAJgARyAQgApkARPz1aMbx"
            "9z+3j6hd/37/pmlNX+7EeTWN77fqxyMr5JmafKcYd4hzSZl2Jbdr0p1jWznGpWRySXT1pFeKb6UY"
            "28vkmuDKSa8a42UeX1uZqiS4WsJ/hRg3l6lqgqsk/B1iPECmLkl2TXa3+LrF2UKmrkl2SjYxHiBT"
            "9yRnJ3tKfB2kSpUpKtF3Axo5AHcm27kfh3HbSsmkDmRk8CKSviPZk2O8psikClxGwJRJrzA4d8f4"
            "KC7VVpm6bEJ1HqxdYlyxL9tk6rrL+G7CVX2rNvA69m3L+0xdRXK/ED/TB+c4L+O2ba1MVwdLlQA6"
            "TBrE2KO/oZVpUpKzhHCobN1jnC7TNJEqtd99WVdVKKszIConWNGPs4m+MjCmx7jcNdPkJO+qzsTY"
            "LxZvXTvmQFS/iPF9IpZ7UplIsqZ/z+JIjH37l3rN5BKEakJF/3ZFVmKM5TKdbdiUJCv7S4y9hZIc"
            "QkmSY5j2DEnB+9jKitv2Zd5kkXb2nTi/jkq+2zIxe/oN8skiZbK1MpFk6FydbslEVfKbVJiwBlQm"
            "khwfD2KcW522yESSYQKXZXrVYkTaExvinB8Xq13jAJWFuiQTVUkHMfLiznUTlakBCOlBmEwkGJyw"
            "PJ2IZ0t6mHi8uDrGWeYVBxGHnE4EMIlTMrHEA/gcKpMJLNe84nylcLx1P0ikMwjoheRN253ifPTn"
            "DKr6HA02AtjJdKX6/P9vnAMN+oM33fJtdc10dxnHMrAWhyDfTjm3kEkZFLcAn8Ftpo3iEOfIJd+p"
            "MkUOfJcAw+9E5jv7uitNJgb7vCp2bMh55rhKkWlXhxF2JseEc/MyrmcQyoMjIe+7f/NtwqBGqFwO"
            "s9xHtSf0OVOVQfxnOzOvR1453jezfc5ty34OeepjZ5ly/BqIjHbsHiSf9TFjsFaZFNWcjbW1TF91"
            "ZpJULjJHs5700238lZEpcnfvXRyXMt1Fymjf2Txb7ICo9iXwzssed5Gcx8ibS5CvBigrqB2Fqtan"
            "ZSbUyzJx2Hz9wefKupF/p7GTvsxzCsZkoSr3Y5mMoTSZVOteh0Hg0IbK7T8Ev+9wHZUiU3anoS8r"
            "UapTt8YVs4iyo6oZ9aM2Tfro9ZU4/tnfQ1RdHkLutOlKW7Z+7MxNpGdtqizHGa5MGh/FZhku2Xfn"
            "8LRMDrevd82CU4R6la/isQQTpnq3985lX2hliuiI43ICfsdVqoi/e1umjFldEVyHOz5VyVqRHJur"
            "1J02v1W4NsqUCPk8qtRDSFROL7/PtGOQsaTrw3rhPa2du+cjxkX6DojPcFnSZT/Q7MRqng87mVTL"
            "Ol2LQP1Mb5kt+1rK5Lasc01aB5bZ3b6UHRATJJq0A0Kx+yGjDY6xT69MHUS6+m+q4nZ37TCJfVpl"
            "cpSo0yxZsa+H6Ziwlsk1aJEbZ93I2l3QOQfbZXKbDR2XLdFELIsWVWqfTI7BiVxruwq14yyPR/Nx"
            "kyaTazB2XLS6CeV6RFbVMbT1bp5rEPgKRyxHwLK5wh2/sMrkKNLkAysrnIdX9Zrb5jlTlSRU+10X"
            "DrObO5H5CPkKxu5376Pa0oXsGBxBO76z+7X1kzIdro0Uh628/32X5V7WYSkRcbj7WkeJayaHfW07"
            "1tZnfqPKMc7qfrs+6G33PlPUGRGOF6lOM+jdfru9l7ROjqOoiS1EpilnRFRauqlxE8rhjI8WJ7q6"
            "LTum4HgKUeZ5iNt2QER1IntJ537d9Gr7HG45r+ITmsXLgRUl6iaT09JtFZXK9qHtMxDJl2Ui5Ojn"
            "TK8wedarxBI8VI2+PBhdmVyO/lK1xxG3rT/V4mx/zeRYjRweSldr72GyNB9bmTqIVBHHN3GPAnG3"
            "rEzdJHKYVa+2nypVuDJ1E6k6UQ9VHw3zYVWZ3ERya0+3vhyGbSovk+PxTt0S7Xq0V6dln90y7wrc"
            "9v4a5/isJsu+9MrkdGHveBdrWt8OoxslYypTBZEi/18Hdu/4do9zOZkilnQOiYgkun9Vql40pWSq"
            "Uo2yfieTI1koB/nSr5leSYTT2vwO7q9gqFgJ+XKQyaIyPQuE4+vt4FWlloFINpVp19Z7B4l2Jn5a"
            "f7OxkymCyAewDjuyI4+/6vbwuv0yL5LowdBloDw7gMTx0BRH2sq08+iv6kLt6uPRXKiWMrE0ibv9"
            "TJUaIpMqUVcGjJN80YOVKtXgQJVnUI32MvXQlNaVKbMaAVWqjUwqiboNiN0Tg+pa6lGcsjJRjfq9"
            "NHgUF6qkTJyhpwWhBss0ced5NJnfS+oS03LbiVzexHRpR4Uv6h0m7YhmRGWaKFLV95IqU06m3U/s"
            "J4nkfFZeBcrJ9Cq8B+V3M2Bt/GZuBuWumb5KtMua32lwOD5GOJ60KTte42Sa8pnProd8ftQ2h1iN"
            "lmnSbN5Zqg60vWa6Q0eRsj4/Ogkq08CZe0o/d4NMzavRM5BKC8u8oSK9w7JPy+jKxMz8k6kTihIq"
            "0w0idlhk0aUfmSDTRToOPrcdE9VAJgARyHSRjrNwxz7tBJmGbX6NZDVc+p5h9N28d7ijx508FeNl"
            "cjsDYSdMJFpY5pl/iTwKRNJDZRpWpZAoDirToCqFSLFQmT6h0xkI3autC8jU+KSeThNCBVjmPcHx"
            "PIms30Gkr6EyNatSSJQHMjWRConyQSajpdrVAYxIHiBT0SrlWiEng0zFKpVbVYSfIFPTB7SvgkQ6"
            "kGmoVEikB5kGSoVIMSDTIKmQKBZkGiAVEu0BmRqLhUR7QaZEeFbUCza6JqIe+IiUC5WpcLVCHi+Q"
            "CUAEyzwAEcgEIAKZAEQgE4AIZAIQgUwAIpAJQAQyAYhAJgARyAQgApkARCATgAhkAhCBTAAikAlA"
            "BDIBiEAmABHIBCACmQAeGv4D51MDUuCoT54AAAAASUVORK5CYII="
        )
        self._icono_photo = None
        self._ico_temp_path = None
        self._aplicar_icono_ventana(self.ventana)

        # Encabezado institucional superior: Título a la izquierda + Subtítulo dorado y botón Créditos a la derecha
        encabezado = tk.Frame(self.ventana, bg=COLOR_GUINDA, height=54)
        encabezado.pack(fill="x")
        encabezado.pack_propagate(False)

        izq_header = tk.Frame(encabezado, bg=COLOR_GUINDA)
        izq_header.pack(side="left", fill="y", padx=12)
        tk.Label(
            izq_header,
            text=f"CLASIFICADOR INTEGRAL v{VERSION}",
            bg=COLOR_GUINDA,
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(side="left", pady=12)

        der_header = tk.Frame(encabezado, bg=COLOR_GUINDA)
        der_header.pack(side="right", fill="y", padx=12)
        self.boton_creditos = tk.Button(
            der_header,
            text="Créditos",
            font=("Segoe UI", 8, "bold"),
            bg="#4A1122",
            fg="#FFFFFF",
            activebackground=COLOR_GUINDA_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            bd=0,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self.mostrar_creditos,
        )
        self.boton_creditos.pack(side="right", pady=13)

        contenedor_principal = tk.Frame(ventana, bg=COLOR_FONDO)
        contenedor_principal.pack(fill="both", expand=True, padx=12, pady=8)

        panel_izquierdo = tk.Frame(
            contenedor_principal, width=280, bg=COLOR_PANEL, bd=1, relief="groove"
        )
        panel_izquierdo.pack(side="left", fill="y", padx=(0, 8))
        panel_izquierdo.pack_propagate(False)

        panel_derecho = tk.Frame(contenedor_principal, bg=COLOR_FONDO)
        panel_derecho.pack(side="right", fill="both", expand=True)

        # ============================================================
        # Documento único del clasificador (sin casilla innecesaria).
        # La categoría queda activa internamente y se muestra como texto.
        # ============================================================
        self.catalogo_ui = [
            ("UI_06_ACTA_NACIMIENTO", "ACTA DE NACIMIENTO", "ACTA"),
        ]
        self.opciones_ui = {}
        self.casillas = []
        self.opciones = {t: tk.BooleanVar(value=(t == "ACTA")) for t in TIPOS}
        self.opciones_separar = {t: tk.BooleanVar(value=True) for t in TIPOS}
        self.crear_un_solo_archivo = tk.BooleanVar(value=False)
        self.separar_carpetas = tk.BooleanVar(value=True)

        frame_checks = tk.LabelFrame(
            panel_izquierdo, text="Documento a extraer",
            bg=COLOR_PANEL, fg=COLOR_ACENTO, font=("Segoe UI", 7, "bold")
        )
        frame_checks.pack(fill="x", padx=6, pady=(4, 2))
        frame_checks.columnconfigure(0, weight=1)

        var_ext = tk.BooleanVar(value=True)
        self.opciones_ui["UI_06_ACTA_NACIMIENTO"] = var_ext
        tk.Label(
            frame_checks, text="ACTA DE NACIMIENTO", font=("Segoe UI", 7, "bold"),
            anchor="w", justify="left", bg=COLOR_PANEL, fg=COLOR_TEXTO,
            wraplength=248,
        ).grid(row=0, column=0, sticky="w", padx=4, pady=3)

# ============================================================

        # Botones de selección de carpeta Origen y Salida lado a lado
        # ============================================================
        frame_carpetas = tk.Frame(panel_izquierdo, bg=COLOR_PANEL)
        frame_carpetas.pack(fill="x", padx=6, pady=(4, 2))
        frame_carpetas.columnconfigure(0, weight=1, uniform="carpetas")
        frame_carpetas.columnconfigure(1, weight=1, uniform="carpetas")

        col_origen = tk.Frame(frame_carpetas, bg=COLOR_PANEL)
        col_origen.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self.boton_origen = tk.Button(
            col_origen,
            text="SELECCIONAR\nCARPETA ORIGEN",
            font=("Segoe UI", 7, "bold"),
            width=14,
            height=2,
            justify="center",
            command=self.seleccionar_origen,
        )
        self.boton_origen.pack()
        self.etiqueta_origen = tk.Label(
            col_origen,
            text="Origen: no seleccionada",
            font=("Segoe UI", 7),
            height=7,
            anchor="n",
            justify="center",
            wraplength=120,
        )
        self.etiqueta_origen.pack(fill="x", pady=(2, 0))

        col_salida = tk.Frame(frame_carpetas, bg=COLOR_PANEL)
        col_salida.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.boton_salida = tk.Button(
            col_salida,
            text="SELECCIONAR\nCARPETA SALIDA",
            font=("Segoe UI", 7, "bold"),
            width=14,
            height=2,
            justify="center",
            command=self.seleccionar_salida,
        )
        self.boton_salida.pack()
        self.etiqueta_salida = tk.Label(
            col_salida,
            text="Salida: no seleccionada",
            font=("Segoe UI", 7),
            height=7,
            anchor="n",
            justify="center",
            wraplength=120,
        )
        self.etiqueta_salida.pack(fill="x", pady=(2, 0))

        # ============================================================
        # Bloque "Procesar folios de mi lista" DEBAJO de las carpetas
        # (Drag & Drop + Selección manual + Pegar listado; SIN Excel)
        # ============================================================
        self.folios = {}
        self.archivos_arrastrados = []
        self.usar_lista = tk.BooleanVar(value=False)

        frame_lista = tk.LabelFrame(
            panel_izquierdo,
            text="Procesar folios de mi lista (Drag & Drop / Selección / Listado)",
            bg=COLOR_PANEL,
            fg=COLOR_ACENTO,
            font=("Segoe UI", 7, "bold"),
        )
        frame_lista.pack(fill="x", padx=6, pady=(4, 3))

        self.check_lista = tk.Checkbutton(
            frame_lista,
            text="Procesar solo los folios de mi lista",
            font=("Segoe UI", 7),
            variable=self.usar_lista,
            command=self.estado_filtro,
        )
        self.check_lista.pack(anchor="w", padx=4, pady=(1, 2))
        self.casillas.append(self.check_lista)

        fila_btns_lista = tk.Frame(frame_lista, bg=COLOR_PANEL)
        fila_btns_lista.pack(fill="x", padx=4, pady=(0, 3))

        self.boton_lista = tk.Button(
            fila_btns_lista,
            text="Editar listado (0)",
            font=("Segoe UI", 7, "bold"),
            command=self.editar_lista,
        )
        self.boton_lista.pack(side="left", fill="x", expand=True, padx=(0, 3))

        self.boton_sel_pdfs = tk.Button(
            fila_btns_lista,
            text="Seleccionar PDFs",
            font=("Segoe UI", 7, "bold"),
            command=self.seleccionar_pdfs_directo,
        )
        self.boton_sel_pdfs.pack(side="left", padx=(0, 3))

        self.boton_limpiar_lista = tk.Button(
            fila_btns_lista,
            text="Limpiar",
            font=("Segoe UI", 7),
            command=self.limpiar_lista_folios,
        )
        self.boton_limpiar_lista.pack(side="left")

        texto_drop = (
            "Arrastra aquí archivos PDF, carpetas o .txt con folios"
            if _TIENE_DND
            else "Usa 'Seleccionar PDFs' o 'Editar listado' para agregar folios"
        )
        self.zona_drop = tk.Label(
            frame_lista,
            text=texto_drop,
            bg="#1D1317",
            fg=COLOR_TEXTO_SEC,
            font=("Segoe UI", 7, "italic"),
            relief="groove",
            bd=1,
            height=2,
            wraplength=253,
            justify="center",
        )
        self.zona_drop.pack(fill="x", padx=4, pady=(0, 4))
        if _TIENE_DND:
            try:
                self.zona_drop.drop_target_register(_DND_FILES)
                self.zona_drop.dnd_bind("<<Drop>>", self._on_drop_archivos)
                panel_izquierdo.drop_target_register(_DND_FILES)
                panel_izquierdo.dnd_bind("<<Drop>>", self._on_drop_archivos)
            except Exception:
                pass
        self.estado_filtro()

        # ============================================================
        # Selector de núcleos OCR + Seguimiento de núcleos activos
        # ============================================================
        frame_cores = tk.Frame(panel_izquierdo, bg=COLOR_PANEL)
        frame_cores.pack(fill="x", padx=6, pady=(2, 1))
        tk.Label(
            frame_cores, text="Núcleos OCR:", font=("Segoe UI", 7, "bold")
        ).pack(side="left", padx=(0, 4))
        self.var_cores = tk.IntVar(value=N_CORES_DEFECTO)
        self.combo_cores = ttk.Combobox(
            frame_cores,
            textvariable=self.var_cores,
            values=list(range(1, N_CORES_MAX + 1)),
            font=("Segoe UI", 7),
            width=3,
            state="readonly",
        )
        self.combo_cores.pack(side="left")
        tk.Label(
            frame_cores, text=f"(de {N_CORES_MAX})", font=("Segoe UI", 7)
        ).pack(side="left", padx=(4, 8))

        self.etiqueta_nucleos_activos = tk.Label(
            frame_cores,
            text=f"Activos: 0/{N_CORES_DEFECTO} en espera",
            font=("Segoe UI", 7, "bold"),
            fg=COLOR_ACENTO,
        )
        self.etiqueta_nucleos_activos.pack(side="right", padx=(4, 0))

        # Búsqueda recursiva opcional: incluye todos los niveles de subcarpetas.
        casilla_subcarpetas = tk.Checkbutton(
            panel_izquierdo,
            text="Incluir subcarpetas (todos los niveles)",
            variable=self.incluir_subcarpetas,
            font=("Segoe UI", 7),
        )
        casilla_subcarpetas.pack(pady=(1, 1))
        self.casillas.append(casilla_subcarpetas)

        # Checkbox de modo diagnóstico
        casilla_debug = tk.Checkbutton(
            panel_izquierdo,
            text="Modo diagnóstico (preview OCR en páginas OTRO/REVISAR)",
            variable=self.debug,
            font=("Segoe UI", 7),
        )
        casilla_debug.pack(pady=(1, 1))
        self.casillas.append(casilla_debug)

        # Barra de progreso general + estado por núcleo
        self.progreso = ttk.Progressbar(
            panel_izquierdo, orient="horizontal", mode="determinate", length=262
        )
        self.progreso.pack(fill="x", padx=6, pady=(2, 1))

        self.etiqueta_progreso = tk.Label(
            panel_izquierdo,
            text="Esperando...",
            font=("Segoe UI", 7),
            height=2,
            justify="center",
            wraplength=262,
        )
        self.etiqueta_progreso.pack(pady=0)

        self.etiqueta_detalle_nucleos = tk.Label(
            panel_izquierdo,
            text="Núcleos OCR: listos",
            font=("Consolas", 7),
            justify="center",
            wraplength=262,
        )
        self.etiqueta_detalle_nucleos.pack(pady=(0, 2))

        fila_ctrl = tk.Frame(panel_izquierdo, bg=COLOR_PANEL)
        fila_ctrl.pack(fill="x", padx=6, pady=(6, 8))
        fila_ctrl.columnconfigure(0, weight=1, uniform="accion_btns")
        fila_ctrl.columnconfigure(1, weight=1, uniform="accion_btns")
        fila_ctrl.columnconfigure(2, weight=1, uniform="accion_btns")

        self.boton_procesar = tk.Button(
            fila_ctrl,
            text="INICIAR\nPROCESO\n▶",
            font=("Segoe UI", 7, "bold"),
            bg=COLOR_EXITO,
            fg="white",
            height=3,
            justify="center",
            command=self.iniciar,
        )
        self.boton_procesar.grid(row=0, column=0, sticky="nsew", padx=(0, 6), ipady=4)

        self.boton_detener = tk.Button(
            fila_ctrl,
            text="DETENER\nPROCESO\n■",
            font=("Segoe UI", 7, "bold"),
            bg=COLOR_ALERTA,
            fg="white",
            height=3,
            justify="center",
            command=self.detener_proceso,
            state="disabled",
        )
        self.boton_detener.grid(row=0, column=1, sticky="nsew", padx=6, ipady=4)

        self.boton_pausa = tk.Button(
            fila_ctrl,
            text="PAUSAR\nPROCESO\n❚❚",
            font=("Segoe UI", 7, "bold"),
            bg="#B26A00",
            fg="white",
            height=3,
            justify="center",
            command=self.pausar_proceso,
            state="disabled",
        )
        self.boton_pausa.grid(row=0, column=2, sticky="nsew", padx=(6, 0), ipady=4)

        # ============================================================
        # Panel derecho: Registro de análisis
        # ============================================================
        cabecera_log = tk.Frame(panel_derecho, bg=COLOR_FONDO)
        cabecera_log.pack(fill="x", pady=(1, 3))
        tk.Label(
            cabecera_log, text="Registro de análisis", font=("Segoe UI", 9, "bold")
        ).pack(side="left", padx=(2, 8))
        self.boton_copiar_log = tk.Button(
            cabecera_log,
            text="Copiar registro",
            font=("Segoe UI", 8, "bold"),
            command=self.copiar_registro,
        )
        self.boton_copiar_log.pack(side="right")

        marco = tk.Frame(panel_derecho, bg=COLOR_FONDO)
        marco.pack(fill="both", expand=True)
        sb = tk.Scrollbar(marco)
        sb.pack(side="right", fill="y")
        self.log_text = tk.Text(
            marco, height=18, width=30,
            font=("Consolas", 7),
            bg=COLOR_LOG, fg=COLOR_TEXTO,
            insertbackground="#BC955C",
            selectbackground=COLOR_GUINDA,
            selectforeground=COLOR_TEXTO,
            relief="flat", bd=4,
            yscrollcommand=sb.set,
        )
        self.log_text.pack(side="left", fill="both", expand=True)
        sb.config(command=self.log_text.yview)

        self._aplicar_estilo_visual()
        self._aplicar_icono_ventana(self.ventana)

        # Ajusta la altura al contenido real y conserva margen bajo los botones.
        self.ventana.update_idletasks()
        alto_panel = fila_ctrl.winfo_y() + fila_ctrl.winfo_reqheight() + 20
        alto_necesario = encabezado.winfo_reqheight() + 16 + alto_panel
        alto_ventana = max(518, alto_necesario)
        self.ventana.geometry(f"605x{alto_ventana}")
        self.ventana.minsize(605, alto_ventana)

        self.ventana.after(50, lambda: self._aplicar_icono_ventana(self.ventana))
        self.ventana.after(100, self.procesar_cola)

    # ============================================================
    # Ícono institucional manos-corazón en todas las ventanas
    # ============================================================
    def _aplicar_icono_ventana(self, win):
        try:
            if self._icono_photo is None:
                raw = base64.b64decode(self._logo_b64)
                self._icono_photo = tk.PhotoImage(data=raw)
                try:
                    pil_img = Image.open(io.BytesIO(raw)).convert("RGBA")
                    tmp_ico = tempfile.NamedTemporaryFile(
                        prefix="clasificador_logo_", suffix=".ico", delete=False
                    )
                    tmp_ico.close()
                    pil_img.save(
                        tmp_ico.name,
                        format="ICO",
                        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64)],
                    )
                    self._ico_temp_path = tmp_ico.name
                except Exception:
                    self._ico_temp_path = None
            win.wm_iconphoto(True, self._icono_photo)
            if self._ico_temp_path and os.path.exists(self._ico_temp_path):
                try:
                    win.iconbitmap(self._ico_temp_path)
                except Exception:
                    pass
                try:
                    win.wm_iconbitmap(self._ico_temp_path)
                except Exception:
                    pass
        except Exception:
            pass

    def _aplicar_estilo_visual(self):
        """Aplica la paleta oscura institucional sin alterar variables ni callbacks."""
        estilo = ttk.Style(self.ventana)
        try:
            estilo.theme_use("clam")
        except tk.TclError:
            pass
        estilo.configure(
            "TProgressbar",
            troughcolor=COLOR_PANEL,
            background=COLOR_ACENTO,
            bordercolor=COLOR_PANEL,
            lightcolor=COLOR_ACENTO,
            darkcolor=COLOR_ACENTO,
        )
        estilo.configure(
            "TCombobox",
            fieldbackground=COLOR_FONDO,
            background=COLOR_GUINDA,
            foreground=COLOR_TEXTO,
            arrowcolor=COLOR_TEXTO,
        )
        estilo.map(
            "TCombobox",
            fieldbackground=[("readonly", COLOR_FONDO)],
            foreground=[("readonly", COLOR_TEXTO)],
        )

        def recorrer(widget):
            for hijo in widget.winfo_children():
                clase = hijo.winfo_class()
                try:
                    if clase in ("Frame", "Labelframe"):
                        fondo = hijo.cget("bg")
                        if fondo in ("#d9d9d9", "SystemButtonFace", ""):
                            fondo = hijo.master.cget("bg") or COLOR_FONDO
                            hijo.configure(bg=fondo)
                        if clase == "Labelframe":
                            hijo.configure(fg=COLOR_ACENTO, bd=1, relief="groove")
                    elif clase == "Label":
                        fondo = hijo.master.cget("bg") or COLOR_FONDO
                        texto = hijo.cget("text")
                        if texto.startswith("CLASIFICADOR INTEGRAL"):
                            hijo.configure(
                                bg=COLOR_GUINDA, fg="#FFFFFF", font=("Segoe UI", 10, "bold")
                            )
                        elif hijo is self.etiqueta_nucleos_activos:
                            hijo.configure(
                                bg=fondo, fg=COLOR_ACENTO, font=("Segoe UI", 7, "bold")
                            )
                        elif hijo is self.zona_drop:
                            hijo.configure(
                                bg="#1D1317", fg=COLOR_TEXTO_SEC, font=("Segoe UI", 7, "italic")
                            )
                        else:
                            hijo.configure(bg=fondo, fg=COLOR_TEXTO)
                    elif clase == "Checkbutton":
                        hijo.configure(
                            bg=COLOR_PANEL,
                            fg=COLOR_TEXTO,
                            selectcolor=COLOR_FONDO,
                            activebackground=COLOR_PANEL,
                            activeforeground="#FFFFFF",
                            disabledforeground="#88777D",
                        )
                    elif clase == "Button":
                        hijo.configure(
                            bg=COLOR_GUINDA,
                            fg="#FFFFFF",
                            activebackground=COLOR_GUINDA_HOVER,
                            activeforeground="#FFFFFF",
                            disabledforeground="#B8A9AE",
                            relief="flat",
                            bd=0,
                            cursor="hand2",
                        )
                    elif clase == "Text":
                        hijo.configure(
                            bg=COLOR_LOG,
                            fg="#EAE2E5",
                            insertbackground="#FFFFFF",
                            selectbackground=COLOR_GUINDA,
                            selectforeground="#FFFFFF",
                            relief="flat",
                            bd=0,
                        )
                    elif clase == "Scrollbar":
                        hijo.configure(
                            bg=COLOR_PANEL,
                            troughcolor=COLOR_FONDO,
                            activebackground=COLOR_GUINDA_HOVER,
                            relief="flat",
                            bd=0,
                        )
                except (tk.TclError, AttributeError):
                    pass
                recorrer(hijo)

        recorrer(self.ventana)

        self.boton_procesar.configure(bg=COLOR_EXITO, activebackground="#388E3C")
        self.boton_detener.configure(bg=COLOR_ALERTA, activebackground="#F4511E")
        self.boton_pausa.configure(bg="#B26A00", activebackground="#D18A16")
        self.boton_origen.configure(bg=COLOR_GUINDA, activebackground=COLOR_GUINDA_HOVER)
        self.boton_salida.configure(bg=COLOR_GUINDA, activebackground=COLOR_GUINDA_HOVER)
        self.boton_lista.configure(bg="#3D2A31", activebackground=COLOR_GUINDA_HOVER)
        self.boton_sel_pdfs.configure(bg="#3D2A31", activebackground=COLOR_GUINDA_HOVER)
        self.boton_limpiar_lista.configure(bg="#3D2A31", activebackground=COLOR_GUINDA_HOVER)
        self.boton_copiar_log.configure(bg="#3D2A31", activebackground=COLOR_GUINDA_HOVER)
        self.boton_creditos.configure(bg="#4A1122", activebackground=COLOR_GUINDA_HOVER)

    # ============================================================
    # Sincronización de los 12 Checkboxes + modo archivo único / separado
    # ============================================================
    def _on_toggle_doc_ui(self, clave_ui, clave_motor):
        if self.procesando:
            return
        activo = self.opciones_ui[clave_ui].get()
        separar = not self.crear_un_solo_archivo.get()

        if clave_motor is not None and clave_motor in self.opciones:
            self.opciones[clave_motor].set(activo)
            self.opciones_separar[clave_motor].set(activo and separar)
            if clave_motor == "RECIBO":
                self.opciones["VECINDAD"].set(activo)
                self.opciones_separar["VECINDAD"].set(activo and separar)

    def _toggle_un_solo_archivo(self):
        un_solo_archivo = self.crear_un_solo_archivo.get()
        separar = not un_solo_archivo
        self.separar_carpetas.set(separar)
        for clave_ui, _, clave_motor in self.catalogo_ui:
            activo = self.opciones_ui[clave_ui].get()
            if clave_motor is not None and clave_motor in self.opciones_separar:
                self.opciones_separar[clave_motor].set(activo and separar)
                if clave_motor == "RECIBO":
                    self.opciones_separar["VECINDAD"].set(activo and separar)

    # ============================================================
    # Ventana de Créditos con ícono manos-corazón
    # ============================================================
    def mostrar_creditos(self):
        top = tk.Toplevel(self.ventana)
        self._aplicar_icono_ventana(top)
        top.title("Créditos · Clasificador Actas de nacimiento")
        top.geometry("380x320")
        top.resizable(False, False)
        top.configure(bg=COLOR_PANEL)
        top.transient(self.ventana)
        top.grab_set()

        cab = tk.Frame(top, bg=COLOR_GUINDA, height=44)
        cab.pack(fill="x")
        cab.pack_propagate(False)
        tk.Label(
            cab,
            text="CRÉDITOS INSTITUCIONALES",
            bg=COLOR_GUINDA,
            fg="#FFFFFF",
            font=("Segoe UI", 10, "bold"),
        ).pack(pady=10)

        texto = (
            "Creador y Desarrollador:\n"
            "Arq. Carlos Omar Aceves y Amigón\n\n"
            "Secretaría de Bienestar del Estado de Puebla\n"
            'Programa de Obra Comunitaria "Por Amor a Puebla"\n\n'
            "Coordinación General de Obra Comunitaria\n"
            "y Trazabilidad Social\n"
            "Departamento de Revisión y Resguardo de\n"
            "Expedientes Unitarios · 2026"
        )
        tk.Label(
            top,
            text=texto,
            bg=COLOR_PANEL,
            fg=COLOR_TEXTO,
            font=("Segoe UI", 9),
            justify="center",
        ).pack(expand=True, padx=20, pady=12)

        tk.Button(
            top,
            text="Cerrar",
            font=("Segoe UI", 9, "bold"),
            bg=COLOR_GUINDA,
            fg="#FFFFFF",
            activebackground=COLOR_GUINDA_HOVER,
            activeforeground="#FFFFFF",
            relief="flat",
            width=14,
            cursor="hand2",
            command=top.destroy,
        ).pack(pady=(0, 14))

    # ============================================================
    # Selección de carpetas Origen y Salida
    # ============================================================
    def _formatear_ruta_etiqueta(self, prefijo, ruta):
        texto_ruta = str(ruta).replace("\\", "\\​").replace("/", "/​")
        return f"{prefijo}: {texto_ruta}"

    def seleccionar_origen(self):
        c = filedialog.askdirectory(title="Seleccionar carpeta origen")
        if c:
            self.carpeta_origen = Path(c)
            self.etiqueta_origen.config(
                text=self._formatear_ruta_etiqueta("Origen", self.carpeta_origen)
            )
            if not self.carpeta_salida:
                self.carpeta_salida = self.carpeta_origen
                self.etiqueta_salida.config(
                    text=self._formatear_ruta_etiqueta("Salida", self.carpeta_salida)
                )

    def seleccionar_salida(self):
        c = filedialog.askdirectory(title="Seleccionar carpeta salida")
        if c:
            self.carpeta_salida = Path(c)
            self.etiqueta_salida.config(
                text=self._formatear_ruta_etiqueta("Salida", self.carpeta_salida)
            )

    # ============================================================
    # Procesar folios de mi lista (Drag & Drop + Selección + Listado; SIN Excel)
    # ============================================================
    def estado_filtro(self):
        activo = self.usar_lista.get() and not self.procesando
        estado_btn = "normal" if activo else "disabled"
        self.boton_lista.config(
            state=estado_btn,
            text=f"Editar listado ({len(self.folios)})",
        )
        self.boton_sel_pdfs.config(state=estado_btn)
        self.boton_limpiar_lista.config(state=estado_btn)
        if activo:
            if self.folios:
                self.zona_drop.config(
                    text=f"Lista activa: {len(self.folios)} folio(s) cargado(s). Puedes soltar más PDFs aquí.",
                    fg=COLOR_ACENTO,
                )
            else:
                self.zona_drop.config(
                    text=(
                        "Arrastra aquí PDFs, carpetas o .txt con folios"
                        if _TIENE_DND
                        else "Pulsa 'Seleccionar PDFs' o 'Editar listado' para cargar folios"
                    ),
                    fg=COLOR_TEXTO_SEC,
                )
        else:
            self.zona_drop.config(
                text="Marca 'Procesar solo los folios de mi lista' para filtrar folios",
                fg="#88777D",
            )

    def limpiar_lista_folios(self):
        self.folios.clear()
        self.archivos_arrastrados.clear()
        self.estado_filtro()

    def _incorporar_rutas_a_lista(self, rutas):
        nuevos_nombres = []
        primera_carpeta = None
        for r in rutas:
            p = Path(r)
            if not p.exists():
                continue
            if p.is_dir():
                if primera_carpeta is None:
                    primera_carpeta = p
                for pdf in sorted(p.iterdir()):
                    if pdf.is_file() and pdf.suffix.lower() == ".pdf":
                        nuevos_nombres.append(pdf.stem)
                        if pdf not in self.archivos_arrastrados:
                            self.archivos_arrastrados.append(pdf)
            elif p.is_file():
                if p.suffix.lower() == ".pdf":
                    if primera_carpeta is None:
                        primera_carpeta = p.parent
                    nuevos_nombres.append(p.stem)
                    if p not in self.archivos_arrastrados:
                        self.archivos_arrastrados.append(p)
                elif p.suffix.lower() in {".txt", ".csv", ".lst"}:
                    try:
                        contenido = p.read_text(encoding="utf-8-sig", errors="ignore")
                        nuevos_nombres.extend(leer_listado(contenido).values())
                    except Exception:
                        pass

        if primera_carpeta and not self.carpeta_origen:
            self.carpeta_origen = primera_carpeta
            self.etiqueta_origen.config(
                text=self._formatear_ruta_etiqueta("Origen", self.carpeta_origen)
            )
            if not self.carpeta_salida:
                self.carpeta_salida = self.carpeta_origen
                self.etiqueta_salida.config(
                    text=self._formatear_ruta_etiqueta("Salida", self.carpeta_salida)
                )

        if nuevos_nombres:
            self.folios.update(leer_listado("\n".join(nuevos_nombres)))
            self.usar_lista.set(True)
            self.estado_filtro()
        return nuevos_nombres

    def _on_drop_archivos(self, event):
        if self.procesando:
            return
        raw = getattr(event, "data", "") or ""
        if not raw:
            return
        try:
            rutas = list(self.ventana.tk.splitlist(raw))
        except Exception:
            rutas = [t.strip("{}") for t in raw.split() if t.strip("{}")]
        self._incorporar_rutas_a_lista(rutas)

    def seleccionar_pdfs_directo(self):
        kwargs = {
            "parent": self.ventana,
            "title": "Seleccionar PDFs con el mouse (Ctrl / Shift / arrastrar)",
            "filetypes": [("Archivos PDF", "*.pdf *.PDF")],
        }
        if self.carpeta_origen and self.carpeta_origen.exists():
            kwargs["initialdir"] = str(self.carpeta_origen)
        rutas = filedialog.askopenfilenames(**kwargs)
        if rutas:
            self._incorporar_rutas_a_lista(rutas)

    def editar_lista(self):
        top = tk.Toplevel(self.ventana)
        self._aplicar_icono_ventana(top)
        top.title("Folios que se van a procesar")
        top.configure(bg=COLOR_PANEL)
        top.transient(self.ventana)
        top.geometry("560x520")
        top.minsize(480, 440)
        top.grab_set()

        tk.Label(
            top,
            text="Pegue su listado de folios (uno por línea) o seleccione/arrastre archivos PDF.",
            bg=COLOR_PANEL,
            fg=COLOR_TEXTO,
            font=("Segoe UI", 9, "bold"),
        ).pack(pady=(10, 4))

        editor = tk.Text(
            top,
            wrap="none",
            undo=True,
            font=("Consolas", 9),
            bg=COLOR_LOG,
            fg="#EAE2E5",
            insertbackground="#FFFFFF",
            selectbackground=COLOR_GUINDA,
            selectforeground="#FFFFFF",
        )
        editor.pack(fill="both", expand=True, padx=12, pady=(4, 8))
        editor.insert("1.0", "\n".join(self.folios.values()))
        editor.focus_set()

        if _TIENE_DND:
            try:
                def _drop_en_editor(ev):
                    raw_ev = getattr(ev, "data", "") or ""
                    try:
                        lista_r = list(top.tk.splitlist(raw_ev))
                    except Exception:
                        lista_r = [x.strip("{}") for x in raw_ev.split() if x.strip("{}")]
                    agregados = self._incorporar_rutas_a_lista(lista_r)
                    if agregados:
                        actual = editor.get("1.0", "end-1c").strip()
                        pref = "\n" if actual else ""
                        editor.insert("end", pref + "\n".join(agregados))

                editor.drop_target_register(_DND_FILES)
                editor.dnd_bind("<<Drop>>", _drop_en_editor)
            except Exception:
                pass

        def seleccionar_pdfs_mouse():
            kwargs = {
                "parent": top,
                "title": "Seleccionar PDFs con el mouse (Ctrl / Shift / arrastrar)",
                "filetypes": [("Archivos PDF", "*.pdf *.PDF")],
            }
            if self.carpeta_origen and self.carpeta_origen.exists():
                kwargs["initialdir"] = str(self.carpeta_origen)
            rutas = filedialog.askopenfilenames(**kwargs)
            if not rutas:
                return
            if not self.carpeta_origen:
                primera_carpeta = Path(rutas[0]).parent
                self.carpeta_origen = primera_carpeta
                self.etiqueta_origen.config(
                    text=self._formatear_ruta_etiqueta("Origen", self.carpeta_origen)
                )
                if not self.carpeta_salida:
                    self.carpeta_salida = self.carpeta_origen
                    self.etiqueta_salida.config(
                        text=self._formatear_ruta_etiqueta("Salida", self.carpeta_salida)
                    )
            nombres = [Path(r).stem for r in rutas]
            actual = editor.get("1.0", "end-1c").strip()
            prefijo = "\n" if actual else ""
            editor.insert("end", prefijo + "\n".join(nombres))

        def aplicar():
            self.folios = leer_listado(editor.get("1.0", "end-1c"))
            self.estado_filtro()
            top.destroy()

        fila = tk.Frame(top, bg=COLOR_PANEL)
        fila.pack(pady=(4, 12))
        tk.Button(
            fila,
            text="Seleccionar PDFs con mouse",
            font=("Segoe UI", 9, "bold"),
            bg="#3D2A31",
            fg="#FFFFFF",
            activebackground=COLOR_GUINDA_HOVER,
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
            command=seleccionar_pdfs_mouse,
        ).pack(side="left", padx=5)
        tk.Button(
            fila,
            text="Aplicar lista",
            font=("Segoe UI", 9, "bold"),
            bg=COLOR_GUINDA,
            fg="#FFFFFF",
            activebackground=COLOR_GUINDA_HOVER,
            relief="flat",
            padx=12,
            pady=4,
            cursor="hand2",
            command=aplicar,
        ).pack(side="left", padx=5)
        tk.Button(
            fila,
            text="Cancelar",
            font=("Segoe UI", 9),
            bg="#3D2A31",
            fg="#FFFFFF",
            activebackground=COLOR_GUINDA_HOVER,
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
            command=top.destroy,
        ).pack(side="left", padx=5)

    def obtener_pdfs(self):
        """Busca PDF en la carpeta origen y, opcionalmente, en todos sus niveles."""
        base = []
        vistos = set()
        if self.carpeta_origen and self.carpeta_origen.exists():
            raiz = self.carpeta_origen.resolve()
            incluir_subcarpetas = self.incluir_subcarpetas.get()
            salida_excluir = None
            if self.carpeta_salida:
                try:
                    salida = self.carpeta_salida.resolve()
                    if salida != raiz and raiz in salida.parents:
                        salida_excluir = salida
                except (OSError, RuntimeError):
                    pass
            candidatos = (
                self.carpeta_origen.rglob("*")
                if incluir_subcarpetas
                else self.carpeta_origen.iterdir()
            )
            patron_salida_fecha = re.compile(
                r"\s\d{2} \d{2} \d{2} \d{2}-\d{2} [AP]M(?: \(\d+\))?$",
                re.IGNORECASE,
            )
            for f in sorted(candidatos):
                if not f.is_file() or f.suffix.lower() != ".pdf":
                    continue
                try:
                    ruta = f.resolve()
                    if salida_excluir and (ruta == salida_excluir or salida_excluir in ruta.parents):
                        continue
                    if incluir_subcarpetas:
                        relativo = ruta.relative_to(raiz)
                        if any(patron_salida_fecha.search(parte) for parte in relativo.parts[:-1]):
                            continue
                except (OSError, RuntimeError, ValueError):
                    ruta = f
                if ruta not in vistos:
                    base.append(f)
                    vistos.add(ruta)
        for f in self.archivos_arrastrados:
            if f.exists() and f.is_file() and f.suffix.lower() == ".pdf":
                try:
                    clave = f.resolve()
                except (OSError, RuntimeError):
                    clave = f
                if clave not in vistos:
                    base.append(f)
                    vistos.add(clave)
        return sorted(base)

    # ============================================================
    # Cola de eventos UI y monitoreo por núcleo activo
    # ============================================================
    def procesar_cola(self):
        try:
            while True:
                m = self.cola.get_nowait()
                tipo = m.get("tipo")
                if tipo == "progreso":
                    self.progreso["value"] = m["valor"]
                    self.etiqueta_progreso.config(text=m["texto"])
                elif tipo == "etapa" and not self.pausa.is_set():
                    self.etiqueta_progreso.config(text=m["texto"])
                    n_act = getattr(self, "nucleos_activos", self.var_cores.get())
                    self.etiqueta_nucleos_activos.config(
                        text=f"Activos: {n_act}/{N_CORES_MAX} en ejecución"
                    )
                    detalle_n = m.get("nucleos_info")
                    if detalle_n:
                        self.etiqueta_detalle_nucleos.config(text=detalle_n)
                elif tipo == "log":
                    self.log_text.insert(tk.END, m["texto"] + "\n")
                    self.log_text.see(tk.END)
                elif tipo == "final":
                    self.finalizar(m["resumen"])
        except queue.Empty:
            pass
        self.ventana.after(100, self.procesar_cola)

    def log(self, texto):
        self.cola.put({"tipo": "log", "texto": texto})

    def detener_proceso(self):
        if self.procesando and not self.detener.is_set():
            self.detener.set()
            self.log(">>> DETENCIÓN SOLICITADA: se guardará el avance del archivo actual...")
            self.boton_detener.config(state="disabled")
            self.boton_pausa.config(state="disabled")

    def pausar_proceso(self):
        if not self.procesando:
            return
        if self.pausa.is_set():
            self.nucleos_activos = max(1, min(N_CORES_MAX, self.var_cores.get()))
            self.combo_cores.config(state="disabled")
            self.pausa.clear()
            self.boton_pausa.config(text="PAUSAR\nPROCESO\n❚❚", bg="#DAA520", fg="black")
            self.etiqueta_nucleos_activos.config(
                text=f"Activos: {self.nucleos_activos}/{N_CORES_MAX} en ejecución"
            )
            self.log(f">>> REANUDADO · Núcleos OCR: {self.nucleos_activos}")
        else:
            self.pausa.set()
            self.combo_cores.config(state="readonly")
            self.etiqueta_progreso.config(
                text=f"Expediente {self.expediente_actual}\nEn pausa · puedes cambiar los núcleos OCR"
            )
            self.etiqueta_nucleos_activos.config(text="Activos: 0 (En pausa)")
            self.boton_pausa.config(text="REANUDAR\nPROCESO\n▶", bg="#1E90FF", fg="white")
            self.log(">>> PAUSADO: se reanuda al pulsar REANUDAR")

    # ============================================================
    # Inicio, ejecución en hilo y finalización
    # ============================================================
    def iniciar(self):
        if self.procesando:
            return
        if not _TIENE_INDRA:
            messagebox.showerror(
                "Motor OCR no encontrado",
                "No se encontró el paquete 'indra_ocr'.\n"
                "Instálalo en tu WinPython con:\n"
                "python -m pip install indra-ocr",
            )
            return

        marcados_ui = [cu for cu, _, _ in self.catalogo_ui if self.opciones_ui[cu].get()]
        if not marcados_ui:
            messagebox.showwarning("Documentos", "Marque al menos un tipo de documento.")
            return

        seleccion = frozenset(tipo for tipo, var in self.opciones.items() if var.get())
        pendientes_ui = [
            etq
            for cu, etq, cm in self.catalogo_ui
            if self.opciones_ui[cu].get() and cm is None
        ]
        if not seleccion and pendientes_ui:
            messagebox.showinfo(
                "Rubros en preparación",
                "Los rubros seleccionados están preparados en la interfaz y pendientes de enlace de extracción:\n• "
                + "\n• ".join(pendientes_ui)
                + "\n\nActive al menos uno de los documentos operativos (Solicitud, INE, CURP, Acta de nacimiento, Comprobantes o Carta compromiso).",
            )
            return

        archivos = self.obtener_pdfs()
        resumen_lista = ""
        if self.usar_lista.get():
            if not self.carpeta_origen and not self.archivos_arrastrados:
                messagebox.showwarning("Origen", "Seleccione la carpeta de los PDF o arrastre archivos.")
                return
            if not self.folios:
                messagebox.showwarning("Lista vacía", "Pegue o seleccione sus folios y pulse Aplicar lista.")
                return
            archivos, resumen_lista = filtrar_archivos(archivos, self.folios)
        if not archivos and not resumen_lista:
            messagebox.showwarning("Aviso", "No hay PDFs en la carpeta origen.")
            return

        if not self.carpeta_origen and self.archivos_arrastrados:
            self.carpeta_origen = self.archivos_arrastrados[0].parent
            self.etiqueta_origen.config(
                text=self._formatear_ruta_etiqueta("Origen", self.carpeta_origen)
            )

        self.carpeta_salida = self.carpeta_salida or (self.carpeta_origen)
        try:
            self.carpeta_salida = crear_carpeta_salida_fecha(self.carpeta_salida)
            self.etiqueta_salida.config(
                text=self._formatear_ruta_etiqueta("Salida", self.carpeta_salida)
            )
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        try:
            n_cores = _aplicar_cores(self.var_cores.get())
        except Exception:
            n_cores = N_CORES_DEFECTO

        self.nucleos_activos = n_cores
        self.expediente_actual = f"1/{len(archivos)}"
        self.procesando = True
        self.estado_filtro()
        for casilla in self.casillas:
            casilla.config(state="disabled")
        self.detener.clear()
        self.pausa.clear()
        self.boton_origen.config(state="disabled")
        self.boton_salida.config(state="disabled")
        self.boton_procesar.config(state="disabled")
        self.boton_detener.config(state="normal")
        self.boton_pausa.config(state="normal", text="PAUSAR\nPROCESO\n❚❚", bg="#DAA520", fg="black")
        self.combo_cores.config(state="disabled")
        self.etiqueta_nucleos_activos.config(
            text=f"Activos: {n_cores}/{N_CORES_MAX} iniciando..."
        )
        self.etiqueta_detalle_nucleos.config(
            text=" | ".join(f"N{k+1}: listo" for k in range(n_cores))
        )
        self.progreso["maximum"] = max(1, len(archivos))
        self.progreso["value"] = 0
        self.log_text.delete("1.0", tk.END)
        self.log(">>> Cargando motor OCR...")
        if pendientes_ui:
            self.log(">>> Rubros visuales pendientes de enlace (omitidos en esta corrida): " + ", ".join(pendientes_ui))

        tipos_separados = frozenset(
            t for t in seleccion if self.opciones_separar[t].get()
        )
        threading.Thread(
            target=self.trabajar,
            args=(
                archivos,
                n_cores,
                self.debug.get(),
                seleccion,
                resumen_lista,
                self.separar_carpetas.get(),
                tipos_separados,
            ),
            daemon=True,
        ).start()

    def trabajar(
        self,
        archivos,
        n_cores,
        diagnostico,
        seleccion,
        resumen_lista="",
        separar_carpetas=False,
        tipos_separados=None,
    ):
        terminados = creados = paginas = errores = 0
        inicio = datetime.now()
        reloj = time.monotonic()
        tipos_detectados = Counter()
        reporte = Path(self.carpeta_salida) / "REPORTE ACTAS DE NACIMIENTO.txt"
        reporte_finalizado = False
        self.log(f"Inicio: {inicio:%Y-%m-%d %H:%M:%S}")
        try:
            if tipos_separados is None:
                separados_set = frozenset(seleccion) if separar_carpetas else frozenset()
            else:
                separados_set = frozenset(tipos_separados) & frozenset(seleccion)
            juntos_set = frozenset(seleccion) - separados_set
            motor = configurar_ocr() if archivos else None
            if motor is not None:
                self.log(">>> Motor OCR listo.")
            destino = self.carpeta_salida
            destino.mkdir(parents=True, exist_ok=True)
            resultados = []
            reporte = destino / "REPORTE ACTAS DE NACIMIENTO.txt"
            with reporte.open("w", encoding="utf-8-sig", buffering=1) as informe:
                informe.write(
                    f"Clasificador v {VERSION}\n"
                    f"Autor: Arq. Carlos Omar Aceves y Amigón\n"
                    f"Origen: {self.carpeta_origen}\nNúcleos OCR: {n_cores}\nIdioma OCR: {IDIOMA}\n"
                )
                informe.write(f"Inicio: {inicio:%Y-%m-%d %H:%M:%S}\n")
                informe.write(
                    "Selección: "
                    + ", ".join(TIPOS[t] for t in TIPOS if t in seleccion)
                    + "\n"
                )
                if separados_set and juntos_set:
                    desc_juntos = ", ".join(TIPOS[t] for t in TIPOS if t in juntos_set)
                    desc_sep = ", ".join(TIPOS[t] for t in TIPOS if t in separados_set)
                    informe.write(
                        f"Salida: mixta | En un solo PDF ({desc_juntos}) y en carpetas separadas ({desc_sep})\n"
                    )
                elif separados_set:
                    informe.write("Salida: carpetas por categoría\n")
                else:
                    informe.write("Salida: un PDF por expediente\n")
                if resumen_lista:
                    informe.write(resumen_lista + "\n")
                    self.log(resumen_lista)
                total = len(archivos)
                for i, pdf in enumerate(archivos):
                    while self.pausa.is_set() and not self.detener.is_set():
                        time.sleep(0.15)
                    if self.detener.is_set():
                        break
                    self.expediente_actual = f"{i+1}/{total}"
                    pct_ini = (i / total * 100) if total else 0.0
                    self.log(f"[{i+1:>4}/{total}]  {pct_ini:>6.2f}%  →  {pdf.name}")

                    estados_hilos = {}
                    lock_hilos = threading.Lock()

                    def etapa(pagina, total_p, accion):
                        ubicacion = f"Página {pagina}/{total_p} · " if pagina is not None else ""
                        tid = threading.get_ident()
                        with lock_hilos:
                            if tid not in estados_hilos:
                                estados_hilos[tid] = len(estados_hilos) + 1
                            num_n = estados_hilos[tid]
                            n_act = getattr(self, "nucleos_activos", n_cores)
                            resumen_n = f"Núcleo {num_n}/{n_act} activo · {ubicacion}{accion}"
                        self.cola.put(
                            dict(
                                tipo="etapa",
                                texto=f"Expediente {i+1}/{total} ({pct_ini:.2f}%)\n{ubicacion}{accion}",
                                nucleos_info=resumen_n,
                            )
                        )

                    try:
                        conteos, detalle = procesar_un_pdf(
                            pdf,
                            destino,
                            motor,
                            self.log,
                            seleccion,
                            self.detener,
                            diagnostico,
                            tipos_detectados,
                            prefijo_normalizado=bool(resumen_lista),
                            separar_carpetas=separar_carpetas,
                            tipos_separados=separados_set,
                            pausa_event=self.pausa,
                            n_workers=lambda: self.nucleos_activos,
                            estado=etapa,
                        )
                        resultados.append((pdf.name, conteos))
                        terminados += 1
                        pdfs_sep = sum(
                            1 for t, n in conteos.items() if t in separados_set and n > 0
                        )
                        pdf_junto = int(
                            any(n > 0 for t, n in conteos.items() if t not in separados_set)
                        )
                        creados += pdfs_sep + pdf_junto
                        paginas += sum(conteos.values())
                    except Exception as exc:
                        errores += 1
                        resultados.append((pdf.name, None))
                        detalle = f"      ✗ {pdf.name} | ERROR: {exc}"
                    self.log(detalle)
                    self.log("")
                    informe.write(detalle.strip() + "\n")
                    pct_fin = ((i + 1) / total * 100) if total else 100.0
                    self.cola.put(
                        dict(
                            tipo="progreso",
                            valor=i + 1,
                            texto=f"{i+1}/{total} ({pct_fin:.2f}%)",
                        )
                    )
                estado = "Detenido" if self.detener.is_set() else "Terminado"
                resumen = (
                    f"{estado}. Procesados: {terminados}/{len(archivos)}. Errores: {errores}.\n"
                    f"PDF creados: {creados}. Páginas extraídas: {paginas}."
                )
                fin = datetime.now()
                segundos = time.monotonic() - reloj
                promedio = f"{segundos / terminados:.2f} s" if terminados else "N/D"
                segundos_redondeados = max(0, int(round(segundos)))
                tiempo_total = (
                    f"{segundos_redondeados // 3600:02d}:"
                    f"{(segundos_redondeados % 3600) // 60:02d}:"
                    f"{segundos_redondeados % 60:02d}"
                )
                informe.write(resumen + "\n")
                informe.write(
                    f"Fin: {fin:%Y-%m-%d %H:%M:%S}\n"
                    f"Tiempo total: {tiempo_total} ({segundos:.2f} s)\n"
                    f"Tiempo promedio por expediente procesado correctamente: {promedio}\n"
                )
                informe.write("\nPáginas detectadas por tipo\n")
                for tipo, cantidad in sorted(tipos_detectados.items()):
                    informe.write(f"  {tipo}: {cantidad}\n")
            reporte_finalizado = True
            self.log(f"Finalización: {fin:%Y-%m-%d %H:%M:%S}")
            self.log(f"Tiempo total: {tiempo_total} ({segundos:.2f} s)")
            self.log(
                "Tiempo promedio por expediente procesado correctamente: "
                + promedio
            )
            if separados_set:
                reportar_cantidades(destino, separados_set, resultados)
            if resumen_lista:
                resumen += "\n" + "\n".join(resumen_lista.splitlines()[:2])
            resumen += f"\nReporte: {reporte}"
        except Exception as exc:
            fin = datetime.now()
            segundos = time.monotonic() - reloj
            promedio = f"{segundos / terminados:.2f} s" if terminados else "N/D"
            segundos_redondeados = max(0, int(round(segundos)))
            tiempo_total = (
                f"{segundos_redondeados // 3600:02d}:"
                f"{(segundos_redondeados % 3600) // 60:02d}:"
                f"{segundos_redondeados % 60:02d}"
            )
            resumen = f"Proceso interrumpido: {exc}"
            self.log(f"Finalización: {fin:%Y-%m-%d %H:%M:%S}")
            self.log(f"Tiempo total: {tiempo_total} ({segundos:.2f} s)")
            self.log(
                "Tiempo promedio por expediente procesado correctamente: "
                + promedio
            )
            if not reporte_finalizado:
                try:
                    existe_reporte = reporte.exists()
                    with reporte.open(
                        "a" if existe_reporte else "w",
                        encoding="utf-8-sig",
                    ) as informe:
                        if not existe_reporte:
                            informe.write(
                                f"Clasificador v {VERSION}\n"
                                f"Inicio: {inicio:%Y-%m-%d %H:%M:%S}\n"
                            )
                        informe.write(f"Estado: {resumen}\n")
                        informe.write(
                            f"Fin: {fin:%Y-%m-%d %H:%M:%S}\n"
                            f"Tiempo total: {tiempo_total} ({segundos:.2f} s)\n"
                            f"Tiempo promedio por expediente procesado correctamente: {promedio}\n"
                        )
                except Exception as error_reporte:
                    self.log(
                        "No fue posible completar el reporte de tiempos: "
                        + str(error_reporte)
                    )
        self.cola.put(dict(tipo="final", resumen=resumen))

    def copiar_registro(self):
        contenido = self.log_text.get("1.0", "end-1c")
        if not contenido.strip():
            return
        self.ventana.clipboard_clear()
        self.ventana.clipboard_append(contenido)
        self.ventana.update()
        self.boton_copiar_log.config(text="✓ Copiado")
        self.ventana.after(1500, lambda: self.boton_copiar_log.config(text="Copiar registro"))

    def finalizar(self, resumen):
        self.procesando = False
        self.pausa.clear()
        self.estado_filtro()
        for casilla in self.casillas:
            casilla.config(state="normal")
        for boton in (self.boton_origen, self.boton_salida, self.boton_procesar):
            boton.config(state="normal")
        self.combo_cores.config(state="readonly")
        self.boton_detener.config(state="disabled")
        self.boton_pausa.config(state="disabled", text="PAUSAR\nPROCESO\n❚❚", bg="#DAA520", fg="black")
        self.etiqueta_nucleos_activos.config(
            text=f"Activos: 0/{self.var_cores.get()} finalizado"
        )
        self.etiqueta_detalle_nucleos.config(text="Núcleos OCR: listos")
        self.etiqueta_progreso.config(text=resumen.split(".")[0])
        self.log(resumen)
        messagebox.showinfo("Clasificación de documentos", resumen)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if _TIENE_DND and _TkinterDnD is not None:
        try:
            ventana = _TkinterDnD.Tk()
        except Exception:
            ventana = tk.Tk()
    else:
        ventana = tk.Tk()
    App(ventana)
    ventana.mainloop()
