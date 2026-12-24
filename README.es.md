# Seurat's Hoard

Estudio de voxels: dibuja modelos voxel en un editor 3D, convierte imágenes y sprites en modelos voxel y expórtalos a MagicaVoxel, Blender/Godot/Unity, una impresora 3D o de vuelta a sprites.

[Read in English](README.md)

## Qué es

Seurat's Hoard es una aplicación local de la familia Hoard (puerto 5250 por defecto). Tiene un editor de voxels y un proceso de generación en el que un modelo de lenguaje diseña y construye modelos voxel a partir de imágenes de referencia, sprites, hojas de sprites o una simple descripción, mientras Seurat se encarga de la geometría, el color, el renderizado y la comparación.

## Qué hace

**Editor** (navegador o ventana Hoard)
- La interfaz está en castellano, o en inglés si el navegador está en otro idioma (`static/english.js` guarda el inglés de cada frase), y el editor 3D usa WebGL. Añade, borra, pinta, rellena, toma muestras de color y dibuja cajas. Puedes usar simetría en X/Z u ocultar las capas superiores. El editor permite deshacer y rehacer, editar la paleta y recuperar versiones del guardado automático. Puedes crear, duplicar, renombrar o mover modelos a la papelera y arrastrar imágenes o archivos `.vox` y `.schem` a la aplicación.

**De imagen a voxels**
- *Rápido* (sin modelo): *sprite 3D* (el sprite como pieza de diorama voxel, la imagen delante y detrás con un grosor redondeado), *inflar* (el frente abombado como un cojín), *extruir* (una losa) o *silueta* (vistas de frente y lado talladas en un bloque, coloreadas desde cada vista).
- *Como agente* (por defecto fuera de la generación automática de personajes por partes): tras un informe de diseño, el modelo de lenguaje ejecuta su programa de voxels y ve el resultado o el error con la línea que falla. Puede mirar el modelo desde cualquier lado y sustituir el programa o editar fragmentos. Si el objetivo son sprites, puede volver a la mejor versión. Cada ejecución que funciona se guarda. Los presupuestos de pasos y tiempo están en Ajustes. Usa `continue_from` para retomar un programa y un informe guardados.
- *En rondas fijas* (`method: code`): el modelo usa la descripción y las imágenes para escribir un informe de diseño y luego un programa Python (elipsoides fundidos, cápsulas cónicas, polígonos, simetría, máscaras de NumPy). Las imágenes orientan el diseño. Seurat ejecuta el programa en un proceso aparte con límite de tiempo y con las importaciones y funciones incorporadas restringidas, muestra el resultado y pide un programa revisado en cada ronda. El tamaño de cuadrícula por defecto lo fija `code_size` (64, ajustable entre 8 y 128).
- *Como operaciones* (`method: ops`): el modelo usa las referencias y sus cuadrículas de píxeles para esculpir la forma con operaciones como elipsoides, cápsulas cónicas y prismas poligonales. Con el pintado automático activado, Seurat aplica las referencias del frente y de detrás sobre la forma. El pintado lateral es configurable. Usa *Rondas de revisión* para elegir cuántas rondas adicionales se permiten. En cada ronda adicional, el modelo recibe los errores de operaciones, si los hay, y una comparación de la silueta frontal si hay referencias. Si la cuadrícula contiene voxels, el modelo recibe también una hoja de contacto de seis vistas. Seurat restaura la cuadrícula anterior si las operaciones la dejan vacía, si `clear` es el único tipo de operación o si la cuadrícula tenía al menos 200 voxels y conserva menos del 25 %. Los papeles de referencia incluyen `front` (frente), `side` (lado), `top` (arriba), `back` (detrás) y `extra`, además de `sheet` para hojas o animaciones y `view` para otra cámara de sprite.
- *Solo desde una descripción*: genera un objeto, un personaje o una escena a partir de texto y elige el tamaño de la cuadrícula. El método seleccionado determina cómo lo construye y revisa Seurat.
- *Personajes por partes* (`method: parts`): en modo automático, una generación nueva con el modelo de lenguaje elige este método cuando hay un sprite lateral (incluso uno encontrado en una hoja de sprites) y el objetivo admite sprites; continuar un modelo ya hecho por partes sigue su propia regla. El sprite lateral define el perfil. Un plan da a cada parte un tipo (`solid`, `fin`, `fan`, `pair`, `wings`, `decal`, `skip`) y puede usar formas marcadas en los sprites de frente y espalda para ajustar su ancho. Seurat comprueba el plan, acerca al cuerpo las alas o las patas que quedan sueltas cuando es posible y pinta desde los sprites de frente y espalda cuando encajan las siluetas. El modelo ve los píxeles asignados a cada parte y el resultado iluminado. Una llamada separada al modelo puede revisar el primer plan que se construye. El panel *Partes del personaje* cambia anchos, envergadura, apertura de alas, separación de patas o tipos de parte y reconstruye el modelo. *Pedir el cambio* (o `continue_from` con una petición) continúa desde el plan guardado.
- *Sprites de juego como objetivo* (`target: sprite`, automático para pixel art pequeño): el método agente usa los sprites para dimensionar la cuadrícula por defecto a razón de aproximadamente un voxel por píxel y juzgar el resultado. El sprite lateral se trata como un perfil por defecto y cuenta doble. El programa puede tallar, rellenar y pintar a partir de él (`carve_side`, `extrude_side`, `paint_side`, `paint_view`). Cada ejecución que funciona muestra el sprite y el modelo desde la misma cámara, con diferencias de silueta (rojo donde falta, azul donde sobra) y puntuaciones de coincidencia. El agente conserva la versión con mejor puntuación.
- *Hojas de sprites y sprites animados*: Seurat lee hasta 96 fotogramas de un GIF, WebP animado o APNG y puede dividir una hoja de sprites en celdas. Detecta la cuadrícula por los huecos o la repetición, o puedes dar las columnas × filas. Usa *Fotogramas* para revisar o cambiar las vistas detectadas. Con el papel `sheet`, cada lado tiene su cámara y los demás fotogramas de ese lado cuentan como poses.
- *Calibración de cámara*: con la calibración activada, la generación por agente con objetivo sprite puede afinar los ángulos de las cámaras para ajustar la silueta al modelo. *Calibrar con el modelo abierto* (`model_sprite_calibrate`) compara con el modelo abierto y puede guardar como ajustes la inclinación de frente/espalda y la lateral.
- *Escenas por partes* (`method: scene`, cuadrículas de hasta 256 por lado): el modelo planifica la escena como cajas para el suelo y los objetos, con tamaños y ubicaciones, y el plan se muestra como cajas antes de construir los objetos. Cada objeto distinto se construye una vez en su propia cuadrícula con un bucle de agente. Seurat fusiona las paletas y puede apoyar los objetos sobre lo que hay debajo. Si hay rondas de revisión y se han construido al menos dos objetos, el modelo revisa una vez la composición.
- *Rondas en 3D*: las rondas con voxels se guardan como instantáneas. Usa *Ver en 3D* para previsualizar una en el editor, o *Guardar como modelo* para guardarla como modelo nuevo (`generate_round` con `save=true`).
- Seurat puede leer pixel art ampliado por un factor entero a su tamaño original y hacer transparente un fondo plano. El selector de referencias admite PNG, JPEG, GIF, WebP y BMP. Usa el gestor de referencias para renombrar o quitar imágenes.

**Renderizado iluminado y animación**
- Las vistas 3D de las hojas de revisión (`look`, `model_look`: `lit`, `lit_front_left`, `lit_back_left`, `lit_back_right`, `lit_front`, `lit_top`, cualquier yaw/pitch, `sheet_lit`) tienen luz real: una luz principal con sombras proyectadas, oclusión ambiental en los pliegues y un suelo que recoge la sombra, calculado sin GPU (ajuste `review_render`: iluminado o plano).
- Animaciones de giro: un plato giratorio del modelo con esa luz, como GIF o WebM (VP9 mediante ffmpeg), desde la pestaña Exportar o `model_spin`.

**Importar y exportar**
- Exporta `.vox` (MagicaVoxel, ida y vuelta), `.glb` (colores por vértice, malla voraz), `.stl` binario en milímetros (malla cerrada, z arriba, ajuste `voxel_mm`), un PNG de una vista admitida o una tira de sprites isométricos desde cuatro lados.
- En **Exportar**, elige **Tira de poses PNG** para obtener una tira rápida o **Secuencia de poses** para reproducir hasta 32 poses guardadas. Fija el tamaño de celda en vóxeles y los píxeles por vóxel. Cada fotograma tiene una duración y un ancla medida desde abajo a la izquierda. **Actualizar** detecta cambios de apoyo en el bucle. **Apoyar** centra la fila visible más baja de una pose sobre la base. Puedes dejar los saltos intencionados. Descarga la tira PNG y el JSON de tiempos y posiciones. **Abrir JSON** vuelve a dibujar la secuencia con los modelos guardados actuales.
- Importa ficheros `.vox` y esquemáticos `.schem` de Minecraft (WorldEdit).
- También convierte una malla 3D (STL, OBJ, 3MF, GLB) en vóxeles con sus colores, hasta 192 por lado (`model_import_mesh`).

**El lenguaje de operaciones.** Ejes: x a la derecha, y arriba, z hacia el espectador; `c` es un índice de paleta y `c: 0` borra. Operaciones: `voxel`, `voxels`, `box`, `line` (con `r`/`r_to`: una cápsula cónica), `prism` (un polígono con grosor: alas, aletas, orejas), `sphere`/`ellipsoid`, `cylinder`, `layer` (filas de píxeles en el plano frontal, lateral o superior), `inflate`, `paint` (recolorea la superficie vista desde un lado), `lathe`, `recolor`, `mirror`, `move`, `clear`. Detalles en `seurat_hoard/voxels.py`.

## Cómo arrancarlo

Usa Python 3.11 o posterior.

Windows:

```powershell
git clone https://github.com/Luissalet/SeuratsHoard.git
cd SeuratsHoard
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m seurat_hoard   # http://127.0.0.1:5250
```

Linux y macOS:

```sh
git clone https://github.com/Luissalet/SeuratsHoard.git
cd SeuratsHoard
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m seurat_hoard   # http://127.0.0.1:5250
```

Abre la dirección que muestra el lanzador. El puerto por defecto es 5250. Con la dirección de escucha y el puerto predeterminados, la URL es http://127.0.0.1:5250. El Hoard Hub también puede arrancar la app. Los modelos, las referencias, los renders, las exportaciones y los ajustes se guardan por defecto en `data/`.

- `--port` o `SEURAT_PORT` fija el puerto preferido. `PORT_STRICT=1` hace que el arranque falle si otra aplicación usa ese puerto. `--data-dir` o `SEURAT_DATA_DIR` cambia la carpeta de datos.
- `--host` fija la dirección de escucha (`127.0.0.1` por defecto). `SEURAT_ALLOWED_HOSTS` añade nombres de servidor admitidos en las peticiones. Usa `--browser` para abrir la app al arrancar. `--no-browser` o `HOARD_NO_BROWSER=1` mantiene cerrado el navegador.

Los ajustes incluyen tamaño y colores de referencias, rondas de revisión, esfuerzo de razonamiento y tokens de pensamiento, pintado automático, calibración de cámara, vistas de revisión iluminadas o planas, límites de escena, trabajos simultáneos, URL y nombre personalizados de un modelo compatible con OpenAI y las escalas de STL y GLB. Los giros en GIF funcionan con las dependencias básicas. Los de WebM necesitan ffmpeg en el PATH o proporcionado por `imageio-ffmpeg`.

## Conexión con Faustus y el Hub

La sonda de solo lectura `seurat_link_health` admite una llamada HTTP autenticada sin argumentos y devuelve el ID y el estado de la app sin consultar trabajos de generación ni modelos.

**Direcciones de familia.** La paleta y la búsqueda del Hub pueden abrir modelos (`hoard://seurat/model/<id>`), exportaciones (`export/<id>[/<formato>]`), referencias (`reference/<id>`, con el localizador `frames`), versiones (`version/<id>/<versión>`), generaciones (`generation/<id>`) y rondas en 3D (`round/<id>/<ronda>`). Al abrir una dirección, la interfaz enfoca y resalta su destino. Si el elemento ha desaparecido, ofrece volver a la lista.

Debajo del editor del modelo guardado, **Relacionado en la familia** consulta la memoria central en la esfera personal con el nombre guardado del modelo. Los nombres genéricos, las vistas previas sin guardar y las referencias quedan fuera de esa consulta. Los enlaces `hoard://` de los informes y resultados se abren mediante el circuito de la familia. En el manifiesto, `x-knowledge` indica que el estudio no publica registros ni eventos en la memoria central.

El manifiesto del plugin es `faustus-plugin.json`. El icono de Faustus abre el panel del copiloto compartido cuando está disponible (`HOARD_COPILOT=0` lo desactiva). El puente MCP por stdio (`mcp_server.py`) conecta con la app local. `SEURAT_URL` fija su dirección y `SEURAT_TOKEN_FILE` apunta al fichero de credenciales de la app (`mcp-token` en la carpeta de datos por defecto). `SEURAT_TOKEN` permite dar la credencial directamente. Usa `SEURAT_BRIDGE_AUTOSTART=0` para desactivar el arranque automático desde un puente directo.

Las integraciones HTTP pueden consultar `GET /api/health`, descubrir herramientas y sus esquemas de argumentos con `GET /api/agent/tools` y llamarlas con `POST /api/agent/call` y la credencial Bearer de la app. Las herramientas de la app se agrupan a continuación.
- Modelos: `model_list`, `model_create`, `model_get` (usa `voxels=true` para obtener la lista de voxels), `model_duplicate`, `model_rename`, `model_resize`, `model_delete`, `model_ops`, `model_program` (con `sprites`), `model_palette`, `model_export`, `model_import_mesh`, `model_import_vox` (también importa `.schem`), `model_versions`, `model_restore`.
- Mirar y comparar: `model_look` (devuelve una imagen, también desde las cámaras del mundo del juego e iluminada desde cualquier lado), `model_sprite_match`, `model_sprite_calibrate`, `model_spin`.
- Referencias: `reference_add`, `reference_list`, `reference_look`, `reference_grid`, `reference_frames`, `reference_delete`.
- Generación: `build_from_image`, `generate_start`, `generate_status`, `generate_list`, `generate_cancel`, `generate_round`, `sprite_parts_read`, `model_from_parts`, `model_parts_adjust`.
- Estado y ajustes: `status`, `settings_get`, `settings_set`.

Las rutas HTTP directas incluyen `POST /api/models/import` para subir `.vox` y `.schem`, `GET /api/models/{model_id}/export/{fmt}` para exportar, `GET /api/models/{model_id}/spin/{fmt}` para giros y `POST /api/models/{model_id}/calibrate` para calibrar cámaras. Usa `POST /api/build` para convertir al instante, `POST /api/generate` y `GET /api/jobs/{job_id}` para generar y `GET /api/references/{ref_id}/frames` para consultar los detalles de los fotogramas. Las rutas `GET /api/jobs/{job_id}/rounds/{rnd}/model` y `POST /api/jobs/{job_id}/rounds/{rnd}/save` permiten previsualizar y guardar una ronda.

**Cambios de los agentes.** Lo que un agente cambia en un modelo puede quedar como propuesta debajo del editor. Cada operación, pieza de un programa, color o nombre es un cambio aparte: conserva unos, descarta otros, deshaz uno. Una operación puede llevar `label` y `reason`, las palabras que lee la persona.

**Con las demás apps.** Un modelo sale como GLB, STL, `.vox` o imagen, como GIF que da la vuelta o como tira de sus cuatro lados. Las imágenes, las piezas 3D y los `.vox` de otras apps entran como modelos.

**Skills.** El bloque `skills` de `faustus-plugin.json` selecciona procedimientos de la biblioteca de la familia, como la construcción de modelos de voxels a partir de sprites. Cuando hay copias en `skills/` dentro de la carpeta de datos de la app, aparecen en las instrucciones para agentes y como prompts de MCP. Usa `skills_list` y `skill_read` para encontrarlas y leerlas. El catálogo compartido puede ofrecer también `skills_library`, `skills_assign` y `skills_refresh`. `HOARD_SKILLS=0` desactiva las skills.

## Estructura del proyecto

| Ruta | Contenido |
|---|---|
| `seurat_hoard/` | la app: almacén, motor de voxels y lenguaje de operaciones, bucles de generación, partes, escenas, cámaras de sprite, hojas, renderizador iluminado, exportadores, API, interfaz web estática |
| `seurat_hoard/hoard_link/` | biblioteca de la familia incluida |
| `mcp_server.py` | puente MCP |
| `faustus-plugin.json` | manifiesto del plugin |
| `tests/` | batería de pruebas |
| `data/` | modelos, referencias, renders, ajustes (no versionados) |

## Pruebas

Con el extra `dev` instalado (`pip install -e ".[dev]"` en el entorno virtual):

```
.venv\Scripts\python -m pytest
```

## Licencia

MIT. Los componentes de terceros se listan en `THIRD_PARTY_NOTICES.md`.
