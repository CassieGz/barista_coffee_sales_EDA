# ☕ Barista Coffee Shop — Análisis Exploratorio de Datos (EDA)

**Dataset:** Barista Coffee Shop Sales Data (Kaggle)  
**Herramientas:** Python · pandas · matplotlib · seaborn  
**Período analizado:** Enero 2020 – Abril 2025  
**Registros:** 100.000 transacciones

---

## 📋 Descripción del proyecto

Análisis exploratorio exhaustivo sobre datos de ventas de una cadena de cafeterías con múltiples sucursales. El objetivo fue evaluar la calidad de los datos, identificar patrones de comportamiento de clientes y detectar inconsistencias en las variables de precios y descuentos.

---

## 🔍 Principales hallazgos

- **Inconsistencia en `total_amount`:** el monto final no responde a la fórmula esperada `(unit_price × qty) × (1 - discount)`. Se crearon variables derivadas (`subtotal_amount`, `diff_total_subtotal`, `ratio_total_subtotal`) para analizar su composición sin alterar los datos originales. Se concluyó que el total incluye cargos adicionales de origen desconocido.
- **17.25% de transacciones** presentan `total_amount < subtotal_amount`, posiblemente por promociones extremas, cupones o errores de imputación.
- **Política de descuentos estructurada:** distribución bimodal con valores discretos predefinidos. Media del 25%.
- **Programa de fidelización sin diferenciación real:** miembros y no miembros presentan distribuciones de gasto similares.
- **Sin outliers** en variables numéricas críticas (método IQR).
- **Sin duplicados** en los 100.000 registros.

---

## 🛠️ Proceso de limpieza

| Problema                                       | Decisión tomada                                                                            |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 24.766 nulos en `promo_type`                   | Imputación por moda (BOGO) para registros con promo; nuevo valor "Sin promo" para el resto |
| Inconsistencia en `total_amount`               | Conservación de datos + análisis mediante variables derivadas                              |
| Columnas temporales separadas                  | Unificación en `order_datetime` + creación de `year` y `month`                             |
| Valores no estandarizados en `customer_gender` | Normalización: Female → F, Male → M                                                        |
| 6 columnas object                              | Conversión a tipo `category` para optimización de memoria                                  |

---

## 📊 Visualizaciones

- Histograma de distribución de ventas
- Histograma superpuesto: miembros vs. no miembros
- Boxplot de `total_amount` por mes
- Scatterplot bivariado precio unitario vs. monto total (color por descuento)
- Heatmap de correlaciones entre variables numéricas

---

## ⚠️ Limitaciones del dataset

- Sin desglose de `total_amount` (taxes, fees, tips no identificados)
- Sin variable de costos → imposible calcular márgenes
- `customer_id` únicos → no permite análisis de comportamiento recurrente
- Distribuciones categóricas excesivamente balanceadas (señal de datos sintéticos)
- Abril 2025 incompleto (hasta día 15)

---

## 📁 Estructura del repositorio

```
📁 coffee-shop-eda
├── barista_eda.py                  ← Script de análisis completo
├── barista_coffee_sales_data_for_eda.csv   ← Dataset original
├── enunciado.pdf                   ← Consigna del trabajo práctico
├── informe_parcial.pdf             ← Informe académico detallado
├── img/                            ← Gráficos generados en el Script
│
└── README.md                       ← Este archivo
```

---

_Proyecto desarrollado como trabajo práctico en la carrera Tecnicatura Universitaria en Programación (UTN FRSN)_
