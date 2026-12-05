# Registro y reconocimiento de rostros con ID

Aplicación de escritorio en Python y OpenCV para detectar rostros, asignarles un ID único y reconocerlos en fotografías o con la cámara en tiempo real.

![Demostración del registro de rostros](<registro-de-rostros .gif>)

## Funciones

- **Foto:** abre una imagen, detecta los rostros y registra los que aún no aparecen en la base local.
- **Captura:** muestra la cámara y permite tomar una fotografía para registrar los rostros detectados.
- **Tiempo real:** reconoce los IDs guardados y registra una sola imagen de referencia cuando detecta una persona nueva.
- Muestra los IDs sobre los rostros y una galería de las personas registradas.
- Permite activar o desactivar la vista espejo.

La detección usa **YuNet** y el reconocimiento facial usa **SFace** de OpenCV. Los recortes y vectores de características se guardan localmente en `Rostros encontrados`; el archivo `personas.json` mantiene el registro para próximas ejecuciones.

## Requisitos

- Python 3.8 o posterior
- Cámara web para los modos **Captura** y **Tiempo real**
- Tkinter, normalmente incluido con Python
- Dependencias de `requirements.txt`

## Instalación y ejecución

Abre una terminal en esta carpeta y ejecuta:

```powershell
python -m pip install -r requirements.txt
python .\rostros_con_id.py
```

Los modelos YuNet y SFace están incluidos en la carpeta del proyecto. Si falta alguno, la aplicación intentará descargarlo al iniciarse; en ese caso se necesita conexión a Internet.

## Uso

Selecciona **Foto** para analizar una imagen. En **Captura**, inicia la cámara y pulsa **Captura** de nuevo para tomar la foto. Selecciona **Tiempo real** para que el programa detecte, reconozca y registre rostros mientras la cámara está activa. Pulsa **Detener** para cerrar la cámara.

Los registros se guardan en `Rostros encontrados/`. Conserva esa carpeta para mantener los IDs entre ejecuciones.

## Autor y contacto

[arturoletonaporras.com](https://arturoletonaporras.com/)
