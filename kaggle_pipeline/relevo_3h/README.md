# Relevo del 8 de diciembre

**Conservar el envío de Daniel `vn22_eof_z0h` (0.51042 público).** La mezcla fija fue la mejor de esta corrida. Obtuvo 0.416398 en validación, frente a 0.4221 de Daniel. Ganó por 0.00043 en la primera quincena de junio y quedó por debajo en los otros dos períodos. El candidato tiene 646.800 filas verificadas y su puntuación pública está pendiente.

| Variante | 16–31 mayo | 1–15 junio | 16–30 junio | Media 20/30/50 % |
|---|---:|---:|---:|---:|
| Daniel, registro histórico | 0.3955 | 0.4525 | 0.4146 | 0.4221 |
| Mezcla fija | 0.389136 | 0.452926 | 0.405386 | 0.416398 |
| Ensamble anterior de tres horas | 0.384864 | 0.451423 | 0.404415 | 0.414607 |

### Reproducir el CSV desde las predicciones guardadas

Usar el entorno Python del proyecto. Descomprimir el archivo compartido `artefactos_relevo_3h.zip` dentro de `predicciones`. Incluye las predicciones de validación por fecha y las predicciones de test que necesita el exportador. Colocar el dataset oficial en `data` o indicar su ubicación con `PASSWORD_DATA_DIR`. Ejecutar desde la raíz del repositorio. Ajustar las dos rutas al equipo.

```powershell
$env:PASSWORD_DATA_DIR = (Resolve-Path '../archivos/hackathon-ia-pucp-2026').Path
$env:PASSWORD_VALIDATION_EXPORT = (Resolve-Path '../predicciones/validacion-git-rh').Path
python kaggle_pipeline/relevo_3h/ensamble_temporal.py
python kaggle_pipeline/relevo_3h/ensamble_temporal.py --export
Get-FileHash (Join-Path $env:PASSWORD_VALIDATION_EXPORT 'sub_3h_mezcla_fija_cv0.4164.csv') -Algorithm SHA256
```

SHA-256 del candidato generado: `cf95f81d4e55638ae87fe86c5a998bd7f2784ae541c835ab746709169b86edf4`. La comparación con el CSV original de Daniel está en [comparacion_final_daniel.json](comparacion_final_daniel.json).

### Reentrenar los tres miembros nuevos

Cada modelo recibe GFS en t−2, t−1 y t. La mezcla usa 55 % del ensamble anterior, 15 % de U-Net, 12 % de FNO y 18 % de MultiScale, salvo a las 00 UTC, cuando usa el ensamble anterior completo. El control `local_synoptic` de 0.4146 se reconstruye con `kaggle_pipeline/src/run_local_kernel.py --synoptic` y los directorios de miembros y ConvNeXt de la corrida anterior.

Usar `kaggle_pipeline/src/run_cv.py` con `--lags three_hour --adaptive-anchor --epochs 24 --batch-size 32 --no-val-selection`. Correr cada fila una vez para validación y otra con `--refit` para entrenar sobre todo el histórico y predecir el test. Fijar `torch.set_float32_matmul_precision("high")` antes de invocar `run_cv.main()` para reproducir la configuración de la corrida con PyTorch 2.11 y CUDA.

| Opciones adicionales | Directorio para `--out-dir` relativo a `PASSWORD_VALIDATION_EXPORT` |
|---|---|
| `--model unet --seed 203 --stop-epoch 12 --phys-extra --topo-extra --wind-head` | `.` |
| `--model fno --seed 304 --stop-epoch 12` | `fno` |
| `--model multiscale --seed 777 --stop-epoch 16 --zero-z` | `multiscale` |

Para obtener las 859.950 filas con fecha, celda, valor observado, U-Net y ensamble anterior, ejecutar `python kaggle_pipeline/relevo_3h/validacion_detallada.py`. Los pesos por variable y escala para las alternativas se estimaron solo con períodos anteriores a cada evaluación. Sus resultados están en [ensamble_final_cv.json](ensamble_final_cv.json). Las pruebas de árboles, kernel entre horas, calibración y punto de rocío quedaron por debajo del ensamble anterior.
