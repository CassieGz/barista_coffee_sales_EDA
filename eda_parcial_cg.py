"""
Este módulo aplica EDA, Análisis Descriptivo y Visualización - Parcial I

"""
# Importación de librerías
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
#import numpy as np

# Importación del dataset en un df
df = pd.read_csv("barista_coffee_sales_data_for_eda.csv")
# ----- Copia auxiliar -----
df_original= df.copy()


# Columnas del df
print("Columnas en df:\n", df.columns.tolist())
print("----------------------------------------")
# Estandarización de nombres de columnas

df.columns = (df.columns
     .str.lower()
     .str.replace(" ","_")
     .str.replace("-", "_")
     .str.replace("/","_")
     .str.replace("(","")
     .str.replace(")","")
     .str.strip("_"))

# Nombres de columnas después de la estandarización
print("Columnas estandarizadas:\n", df.columns.tolist())
print("----------------------------------------")
# Inspección inicial (shape, info, descripcion,dtypes)
print("Dimensión del Df:\n", df.shape)
print("----------------------------------------")
print("Estadística descriptiva del Df:\n", df.describe())
print("----------------------------------------")
# Primeras filas
print("Primeras filas:\n", df.head())
print("----------------------------------------")

#Muestra columna temporal
print("Muestra de la fila order_date:\n", df["order_date"].head(10))
print("Muestra de la fila order_time:\n", df["order_time"].head(10))

print("----------------------------------------")

# Conversión de columna temporal a tipo fecha -- c/formato mm/dd/yy(ISO std 8601)

df["order_date"]= pd.to_datetime(df["order_date"], errors="coerce")

print("Fechas después de la conversión:\n", df["order_date"].head(10))
print("----------------------------------------")

# Creación de columnas auxiliares
df["order_datetime"]= pd.to_datetime(df["order_date"].astype(str) + " " + df["order_time"])
df["year"] = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month

print(df[["order_date","order_time","order_datetime", "year", "month"]].head(10))
print("----------------------------------------")

# Auditoría
# Detección de nulos -- Tratamiento
print("Total de valores nulos:\n", df.isna().sum())
print("----------------------------------------")

# Detección de tokens nulos

tokens_nulos = {""," ","  ","na","NA","NAN","nan","N/A","-","Desconocido","desconocido","Unknown","unknown"}
for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].replace(list(tokens_nulos), pd.NA)

print("Valores después de normalizar nulos(pd.NA):\n ",df.isna().sum().sort_values(ascending=False).head(12))
print("----------------------------------------")

# Tipos de promo con nulos
print("Valores de la columna promo_type:\n",df["promo_type"].value_counts(dropna=False))

# Verifico la columna promo_applied para ver la relación con promo_type

print("\nRelación promo_applied y promo_type nulo:\n")
print(df[df["promo_type"].isnull()]["promo_applied"].value_counts())
print("----------------------------------------")

# Tipos de promo sin nulos

print(" Valores de promo_type sin nulos:\n", df["promo_type"].value_counts())
print("----------------------------------------")

# Al tratarse de una variable cualitativa imputo los nulos con donde promo_applied true a la moda
# moda 
promo_frecuente= df["promo_type"].mode()[0]
print("\nPromo frecuente aplicada:\n", promo_frecuente)

# Imputación de la moda a los nulos cuyo promo_applied es true

mask = (df["promo_applied"] == True) & (df["promo_type"].isnull())
df.loc[mask, "promo_type"] = promo_frecuente

# Imputo los valores restantes cuyo promo_applied es false a "Sin promo"

df["promo_type"] = df["promo_type"].fillna("Sin promo")

# Valores después de la limpieza
print("Valores de promo_type después de la normalización de nulos\n")
print(df["promo_type"].value_counts())

print("----------------------------------------")
# Duplicados
print("Valores duplicados exactos:\n", df.duplicated().sum())
# Clientes recurrentes
clientes_recurrentes = df.groupby("customer_id").size()
print("Clientes con múltiples compras:", (clientes_recurrentes > 1).sum())
print("----------------------------------------")
# Tipos incorrectos
# Auditoria de tipos de datos
print("Tipos de datos actuales:\n",df.dtypes)
print("----------------------------------------")
# Conversión de variables categóricas para ahorrar memoria

variables_cat=["product_category", "store_location","customer_gender","customer_discovery_source","payment_method", "promo_type"]

for col in variables_cat:
    df[col]=df[col].astype("category") 

print("\nCantidad de variables categoricas convertidas: ", len(variables_cat))
print("\nTipos de datos actuales después de la conversión de variables categóricas:\n",df.dtypes)
print("----------------------------------------")

# Verificación de dominios
print("Verificación de Dominios\n")
# Exploración y verificación de variables categóricas
# Gender
print("Género:")
print("*Gender antes de la normalización:\n",df["customer_gender"].value_counts())

# Mapeo de Gender
df["customer_gender"]=df["customer_gender"].cat.rename_categories(
    {
        "Female":"F",
        "Male":"M",
        "Other":"Other"
    }
)

print("\n* Gender mapeado:\n",df["customer_gender"].value_counts())
print("----------------------------------------")
# Conjuntos válidos
valid_gender={"F","M","Other"}
# Detección de gender fuera de Dominio
bad_gender= df[~df["customer_gender"].isin(valid_gender)]
print("Géneros fuera de Dominio\n", bad_gender["customer_gender"].value_counts(dropna=False))
print("----------------------------------------")

# Product_category
print("Categoría de producto:\n",df["product_category"].value_counts())
# Conjuntos válidos en product_category
valid_product_cat={"Merchandise","Pizza","Cold Drinks","Coffee","Tea","Snacks","Cake"}
# Detección de product_category fuera de Dominio
bad_product_cat= df[~df["product_category"].isin(valid_product_cat)]
print("\nCategoría de producto fuera de Dominio\n", bad_product_cat["product_category"].value_counts(dropna=False))
print("----------------------------------------")

# Store_location
print("Ubicación de la sucursal\n",df["store_location"].value_counts())

valid_store_location ={"Suburbs","Downtown","Uptown","Airport"}
# Detección de store_location fuera de Dominio
bad_store_location = df[~df["store_location"].isin(valid_store_location)]
print("\nUbicación de la sucursal fuera de Dominio\n", bad_store_location["store_location"].value_counts(dropna=False))
print("----------------------------------------")

# Customer_discovery_source
print("Descubrimiento del cliente\n",df["customer_discovery_source"].value_counts())

valid_customer_discovery ={"Social Media","Event","Walk-in","Friend","Online Ad"}
# Detección de customer_discovery_source fuera de Dominio
bad_customer_discovery = df[~df["customer_discovery_source"].isin(valid_customer_discovery)]
print("\nDescubrimiento del cliente fuera de Dominio\n", bad_customer_discovery["customer_discovery_source"].value_counts(dropna=False))
print("----------------------------------------")
# Payment_method
print("Métodos de Pago\n",df["payment_method"].value_counts())

valid_payment_method ={"UPI","Wallet","Card","Cash"}
# Detección de payment_method fuera de Dominio
bad_payment_method = df[~df["payment_method"].isin(valid_payment_method)]
print("\nMétodos de pago fuera de Dominio\n", bad_payment_method["payment_method"].value_counts(dropna=False))
print("----------------------------------------")

# Exploración de variables booleanas --- solo True y False
print("Variables booleanas")
print("\n",df["loyalty_member"].value_counts())
print("\n",df["is_repeat_customer"].value_counts())
print("\n",df["promo_applied"].value_counts())
print("----------------------------------------")
print("Dominio de fechas\n")
# Verificar order_date pertenece a un rango razonable
print("Fecha más antigua:",df["order_date"].min(),"\nFecha máxima:", df["order_date"].max())
print("----------------------------------------")

# Explorar variables numéricas
# Customer_age
print("Verificación de Dominios de variables numéricas\n")
print("Edad:")

invalid_condition = (df["customer_age"] < 0) | (df["customer_age"]> 120)
invalid_age= df[invalid_condition]

if invalid_age.empty:
    print("No existen clientes con edades inválidas")
else:
    print("\nClientes con edades inválidas:\n", invalid_age[["customer_id","customer_age"]].head())
print("----------------------------------------")

# Verificación de dominio de qty - unit_price - discount_applied - total_amount
print("Variable qty:\n")
print("Cantidad mínima:", df["qty"].min(), "\nCantidad máxima:", df["qty"].max())
print("----------------------------------------")
print("Precio unitario mínimo en el dataset",df["unit_price"].min(),"\nPrecio unitario máximo en el dataset", df["unit_price"].max())
print("----------------------------------------")
print("Cálculo de precios unitarios útiles\n")
# Cálculo de precio promedio general de la tienda
precio_prom= df["unit_price"].mean()
print("Precio promedio unitario",precio_prom)
# Cálculo del precio típico - es menos afectado por valores atipicos
precio_tipico= df["unit_price"].median()
print("Precio típico unitario",precio_tipico)

# Cálculo del precio promedio ponderado por venta -- refleja el precio promedio real de venta
ppp= ((df["unit_price"]*df["qty"]).sum())/(df["qty"].sum()) 
print("Precio promedio real de venta:",ppp)

# Si el promedio simple > mediana, puede indicar que hay productos con precios significativamente más altos (sesgo a la derecha).
print("----------------------------------------")
print("Descuento mínimo aplicado",df["discount_applied"].min(),"\nDescuento máximo aplicado", df["discount_applied"].max())
print("----------------------------------------")
print("Valor total mínimo de ventas",df["total_amount"].min(),"\nValor total máximo de ventas" ,df["total_amount"].max())
print("----------------------------------------")

# Verificación de la consistencia de los datos relacionados con la orden
print("Exploración de datos de la orden\n")
print(df[["unit_price", "qty","discount_applied", "total_amount"]].head(10))

# Creo la columna subtotal para det el precio base
print("----------------------------------------")
# Exploracion de las relaciones entre variables
print("Existe inconsistencia en la columna total amount")
print("Exploración de las relaciones entre variables relacionadas con el total amount")
# Creo una columna aux para el precio base
df["subtotal_amount"]= df["unit_price"]*df["qty"]

# Creo la columna ratio para la relac total/subtotal
#  Ratios mostraran si hay algun patron --valores >1 fees <1 desc globales
df["ratio_total_subtotal"] = df["total_amount"] / df["subtotal_amount"]
print(df["ratio_total_subtotal"].describe())

sns.histplot(df["ratio_total_subtotal"], bins=50)
plt.savefig("histograma_ratio_total_subtotal.png", dpi=300, bbox_inches='tight')
plt.show()

print("----------------------------------------")
# Distribucion discount_applied --para ver si estan centrados en ciertos rangos o son dispersos
print(df["discount_applied"].describe())
print("----------------------------------------")
# Gráficp
sns.histplot(df["discount_applied"], bins=50)
plt.savefig("histograma_discount_applied.png", dpi=300, bbox_inches='tight')
plt.show()

print("----------------------------------------")
# Creo la columna diff_total_subtotal
# Explorar total_amount - subtotal_amount
df["diff_total_subtotal"] = df["total_amount"] - df["subtotal_amount"]
# Gráfico
sns.histplot(df["diff_total_subtotal"], bins=50)
plt.savefig("histograma_dif_total_subtotal_sin_media.png", dpi=300, bbox_inches='tight')
plt.show()

print(df["diff_total_subtotal"].describe())
print("----------------------------------------")

sns.histplot(df["diff_total_subtotal"], bins=50)
plt.axvline(df["diff_total_subtotal"].mean(), color='red', linestyle='--', label='Media')
plt.legend()
plt.savefig("histograma_diff_total_subtotal.png", dpi=300, bbox_inches='tight')
plt.show()

# Análisis de casos negativos en diff_total_subtotal
casos_negativos = df[df["diff_total_subtotal"] < 0]
print(f"Registros con diferencia negativa: {len(casos_negativos)}")
print(f"Porcentaje del total: {len(casos_negativos)/len(df)*100:.2f}%")
print("\nCaracterísticas de estos casos:\n")
print(casos_negativos[["unit_price", "qty", "discount_applied", 
                       "subtotal_amount", "total_amount", 
                       "diff_total_subtotal"]].describe())

# Valores negativos con promociones
print("\nValores negativos y promo aplicada\n")
print(casos_negativos["promo_applied"].value_counts())

#Valores negativos y tipo de promocion
print("\nValores negativos y tipos de promo\n")
print(casos_negativos["promo_type"].value_counts())

print("----------------------------------------")

# Derivación de métricas
print("Derivación de métricas\n")
# Ventas por mes
ventas_mensuales = df.groupby(["year", "month"])["total_amount"].sum().sort_index()
print("Ventas mensuales por año\n",ventas_mensuales)
# Variación porcentual mensual
ventas_mensuales_porcent = ventas_mensuales.pct_change() * 100
# Normalizo el NaN del primer mes ya que em eme 2020 empieza el dataset y no tengo ventas ant
ventas_mensuales_porcent=ventas_mensuales_porcent.fillna(0)
print("Variación porcentual mensual\n",ventas_mensuales_porcent)

print("----------------------------------------")
# Ventas por género
ventas_por_genero = df.groupby("customer_gender", observed=True)["total_amount"].sum()
print("Ventas agrupadas por género\n",ventas_por_genero)
print("----------------------------------------")
# Promedio de total amount por compra y por género
prom_tamount_agg= df.groupby("customer_gender",observed=True)["total_amount"].agg(['count', 'mean', 'sum'])
print("Promedio de total amount por compra y por género\n",prom_tamount_agg)
print("----------------------------------------")
# Promedio de ventas por edad
promedio_por_edad = df.groupby("customer_age")["total_amount"].mean()
print("Promedio ventas por edad\n",promedio_por_edad)
print("----------------------------------------")
# Promedio de ventas por categoria
ventas_categoria = df.groupby("product_category",observed=True)["total_amount"].mean()
print("Promedio de ventas por categoría de producto\n",ventas_categoria)
print("----------------------------------------")
# Promedio de descuento aplicado según membresia de fidelidad
desc_por_loyalty = df.groupby("loyalty_member")["discount_applied"].mean()
print("Promedio de descuento segun membresia de fidelidad\n",desc_por_loyalty)

# boxplot para ver distribución
sns.boxplot(x="loyalty_member", y="discount_applied", data=df)
plt.title("Distribución de descuentos según membresía de lealtad")
plt.savefig("Boxplot_desc_segun_membresia.png", dpi=300, bbox_inches='tight')
plt.show()

print("----------------------------------------")
# Detección de Outliers
print("Outliers\n")
# Total_ amount
plt.figure(figsize=(6,4))
sns.boxplot(x=df["total_amount"])
plt.title("Boxplot de total_amount")
plt.tight_layout()
plt.savefig("boxplot_age.png",dpi=150)
plt.close()

# Detección estadística - Regla IQR
Q1_total_amount = df["total_amount"].quantile(0.25)
Q3_total_amount = df["total_amount"].quantile(0.75)
IQR_total_amount = Q3_total_amount - Q1_total_amount

lim_inf_ta = Q1_total_amount - 1.5 * IQR_total_amount
lim_sup_ta =Q3_total_amount + 1.5 * IQR_total_amount

outliers_total_amount = df[(df["total_amount"] < lim_inf_ta) | (df["total_amount"]>lim_sup_ta)] 
print("Cantidad de outliers en total amount", len(outliers_total_amount))

# Outlier unit_price
Q1_unit_price = df["unit_price"].quantile(0.25)
Q3_unit_price = df["unit_price"].quantile(0.75)
IQR_unit_price = Q3_unit_price - Q1_unit_price

lim_inf_up = Q1_unit_price - 1.5 * IQR_unit_price
lim_sup_up =Q3_unit_price + 1.5 * IQR_unit_price

outliers_unit_price = df[(df["unit_price"] < lim_inf_up) | (df["unit_price"]>lim_sup_up)] 
print("Cantidad de outliers en precio unit", len(outliers_unit_price))

# Outlier diff_total_subtotal
Q1_diff_total_subtotal = df["diff_total_subtotal"].quantile(0.25)
Q3_diff_total_subtotal = df["diff_total_subtotal"].quantile(0.75)
IQR_diff_total_subtotal = Q3_diff_total_subtotal - Q1_diff_total_subtotal

lim_inf_dts = Q1_diff_total_subtotal - 1.5 * IQR_diff_total_subtotal
lim_sup_dts =Q3_diff_total_subtotal + 1.5 * IQR_diff_total_subtotal

outliers_diff_ts = df[(df["diff_total_subtotal"] < lim_inf_dts) | (df["diff_total_subtotal"]>lim_sup_dts)] 
print("Cantidad de outliers en diff total subtotal", len(outliers_diff_ts))
print("----------------------------------------")

# 3 Análisis descriptivo
total_venta = df["total_amount"]
print("\nAnálisis descriptivo de la columna total de venta\n")
print("Media:", total_venta.mean())
print("Mediana:", total_venta.median())
print("Amplitud", (total_venta.max() - total_venta.min()))
print("Varianza:",total_venta.var())
print("Desviación estándar:", total_venta.std())
print("Rango:", total_venta.max()-total_venta.min())
print("Mínimo:", total_venta.min())
print("Máximo:", total_venta.max())
print("\nCuartiles:\n", total_venta.quantile([0.25,0.5,0.75]))
# Moda aplicada a variable categorica
print("\nModa en categoría de producto:\n", df["product_category"].mode())
print("----------------------------------------")
# 4 Visualización ----------
# Histograma simple de variable numérica
sns.histplot(df["total_amount"], bins=30, kde=True)
plt.title("Distribución del monto total de venta")
plt.xlabel("Total amount ($)")
plt.ylabel("Frecuencia")
plt.savefig("Histograma_variable_numerica.png", dpi=300, bbox_inches='tight')
plt.show()
# ----------
# Histograma superpuesto  de dos variables  comparables.
# Histograma del total de ventas para clientes leales
sns.histplot(
    data=df,
    x="total_amount",      # variable continua en el eje X
    bins=30,               # cantidad de intervalos
    alpha=0.6,             # transparencia
    label="Miembros leales",
    color="skyblue",       
    kde=True,              # línea suavizada
    stat="count",          # cuenta de registros por bin
    element="bars"
)

# Histograma del total de ventas para clientes no leales (superpuesto)
sns.histplot(
    data=df[df["loyalty_member"] == False],
    x="total_amount",
    bins=30,
    alpha=0.6,
    label="No miembros",
    color="salmon",
    kde=True,
    stat="count",
    element="bars"
)

# Etiquetas y título
plt.xlabel("Monto total de la venta ($)")
plt.ylabel("Frecuencia")
plt.title("Distribución del monto total de venta según membresía de lealtad")
plt.legend()
plt.tight_layout()
plt.savefig("Histograma_superpuesto_de_monto_ventas_por_fidelidad.png", dpi=300, bbox_inches='tight')
plt.show()
# ----------
# Boxplot de total_amount por mes
plt.figure(figsize=(6,4))
sns.boxplot(x='month', y='total_amount', data=df)
plt.title('Distribución de total_amount por mes')
plt.xlabel('Mes')
plt.ylabel('Total Amount')
plt.savefig("boxplot_total_amount_mes.png",dpi=150)
plt.show()
# ----------
# Scatterplot  bivariado con una  dimensión  adicional (color o tamaño)
# color
sns.scatterplot(
    data=df,
    x="unit_price",          
    y="total_amount",        
    hue="discount_applied",  # color
    alpha=0.5,
    s=20 
)

# Etiquetas de los ejes
plt.xlabel("Precio unitario ($)")
plt.ylabel("Monto total de la venta ($)")

# Título
plt.title("Relación entre precio unitario y monto total con descuento aplicado")

# Ajuste de márgenes
plt.tight_layout()
plt.savefig("ScatterPlot_relacion_pvu_y_mt_cDesc.png", dpi=300, bbox_inches='tight')
plt.show()
#----------
# HeatMap de correlaciones entre 3 o mas variables numéricas
# Selección de variables numéricas de interés
corr = df[["unit_price", "qty", "total_amount", "discount_applied", "diff_total_subtotal"]].corr()

sns.heatmap(
    corr,
    annot=True,       # muestra los valores
    fmt=".2f",        # 2 decimales
    cmap="magma",  # paleta de colores
    vmin=-1, vmax=1,  # escala fija para correlación
    square=True       # celdas cuadradas
)

plt.title("Correlación entre variables de ventas")
plt.tight_layout()
plt.savefig("Heatmap_de_correlaciones.png", dpi=300, bbox_inches='tight')
plt.show()

# Inspección final del df limpio
print("Dimensión del Df limpio:\n", df.shape)
print("----------------------------------------")
print("Estadística descriptiva del Df limpio:\n", df.describe())
print("----------------------------------------")
print("Tipos de datos df limpio:\n", df.dtypes)
