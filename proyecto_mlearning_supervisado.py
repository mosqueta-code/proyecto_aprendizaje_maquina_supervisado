"""Proyecto: Predicción inteligente de gasto en clientes"""

# =============================================
# Sección 1: Fundamentos del Aprendizaje de Máquina
# =============================================

# Exploración inicial del dataset
import pandas as pd

# Cargar dataset
df = pd.read_csv("Walmart_customer_purchases.csv")

# Vista general de las primeras filas
print("Primeras filas:")
print(df.head())

# Información general del dataset
print("\nInformación general del dataset:")
print(df.info())

# Estadísticas descriptivas de variables numéricas
print("\nEstadísticas descriptivas:")
print(df.describe())

# Conteo de valores nulos por columna
print("\nValores nulos:")
print(df.isnull().sum())

# Conteo de valores duplicados
print("\nValores duplicados:")
print(df.duplicated().sum())

# Exploración de variables categóricas
print("\nVariables categóricas:")
categorical_cols = ["Gender","City", "Category","Product_Name","Payment_Method","Discount_Applied","Repeat_Customer"]
for col in categorical_cols:
    print(f"\nDistribución de {col}:")
    print(df[col].unique())

# =============================================
# Sección 2: Preprocesamiento y escalamiento de datos
# =============================================
# &
# =============================================
# Sección 3: Nivel de Ajuste del Modelo y Validación cruzada 
# =============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import category_encoders as ce

# --- Transformación de la columna fecha ---
df['Purchase_Date'] = pd.to_datetime(df['Purchase_Date'])

# Crear nuevas variables
df['Year'] = df['Purchase_Date'].dt.year
df['Month'] = df['Purchase_Date'].dt.month
df['DayOfWeek'] = df['Purchase_Date'].dt.dayofweek  # 0=Lunes, 6=Domingo

# --- Conversión variables Binarias -> 0/1 ---
binary_cols = ['Discount_Applied', 'Repeat_Customer']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# --- Tratamiento de outliers con IQR ---
Q1 = df['Purchase_Amount'].quantile(0.25)
Q3 = df['Purchase_Amount'].quantile(0.75)
IQR = Q3 - Q1

# Filtramos registros dentro del rango permitido
df = df[(df['Purchase_Amount'] >= Q1 - 1.5*IQR) & 
        (df['Purchase_Amount'] <= Q3 + 1.5*IQR)]

# --- Definición de columnas ---
numeric_features = ['Age', 'Rating']
onehot_features = ['Gender', 'Category', 'Payment_Method']
target_features = ['City', 'Product_Name']

X = df.drop(columns=['Customer_ID', 'Purchase_Date', 'Purchase_Amount'])
y = df['Purchase_Amount']

# --- Preprocesamiento con ColumnTransformer ---
# TargetEncoder se aplica fuera del ColumnTransformer porque no está integrado en sklearn
target_encoder = ce.TargetEncoder(cols=target_features)
X[target_features] = target_encoder.fit_transform(X[target_features], y)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), onehot_features)
    ],
    remainder='passthrough'  # mantiene las columnas binarias ya transformadas
)

# --- Pipeline completo ---
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# División entrenamiento / prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entrenamiento
pipeline.fit(X_train, y_train)

# Predicciones
y_train_pred = pipeline.predict(X_train)
y_test_pred = pipeline.predict(X_test)

# Métricas entrenamiento
train_mae = mean_absolute_error(y_train, y_train_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
train_r2 = r2_score(y_train, y_train_pred)

# Métricas prueba
test_mae = mean_absolute_error(y_test, y_test_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
test_r2 = r2_score(y_test, y_test_pred)

print("Errores en Entrenamiento:")
print("MAE:", train_mae, "RMSE:", train_rmse, "R²:", train_r2)

print("\nErrores en Prueba:")
print("MAE:", test_mae, "RMSE:", test_rmse, "R²:", test_r2)

# --- Validación cruzada ---
kf = KFold(n_splits=5, shuffle=True, random_state=42)

mae_scores = -cross_val_score(pipeline, X, y, cv=kf, scoring='neg_mean_absolute_error')
rmse_scores = np.sqrt(-cross_val_score(pipeline, X, y, cv=kf, scoring='neg_mean_squared_error'))
r2_scores = cross_val_score(pipeline, X, y, cv=kf, scoring='r2')

print("\nResultados Validación Cruzada (5-Folds):")
print("MAE promedio:", mae_scores.mean())
print("RMSE promedio:", rmse_scores.mean())
print("Resultados validación cruzada (R²):", r2_scores)
print("R² promedio:", r2_scores.mean())
print(f"Variabilidad de los errores: {mae_scores.std():.2f}\n")

# =============================================
# Sección 4: Regresiones
# =============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import category_encoders as ce

# --- Cargar dataset ---
df = pd.read_csv("Walmart_customer_purchases.csv")
df = df.drop_duplicates()

# --- Transformación de fecha ---
df['Purchase_Date'] = pd.to_datetime(df['Purchase_Date'])
df['Year'] = df['Purchase_Date'].dt.year
df['Month'] = df['Purchase_Date'].dt.month
df['DayOfWeek'] = df['Purchase_Date'].dt.dayofweek

# --- Variables binarias -> 0/1 ---
binary_cols = ['Discount_Applied', 'Repeat_Customer']
for col in binary_cols:
    df[col] = df[col].map({'Yes': 1, 'No': 0})

# --- Tratamiento de outliers con IQR ---
Q1 = df['Purchase_Amount'].quantile(0.25)
Q3 = df['Purchase_Amount'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['Purchase_Amount'] >= Q1 - 1.5*IQR) & 
        (df['Purchase_Amount'] <= Q3 + 1.5*IQR)]

# --- Definición de columnas ---
numeric_features = ['Age', 'Rating', 'Year']
onehot_features = ['Gender', 'Category', 'Payment_Method', 'Month', 'DayOfWeek']
target_features = ['City', 'Product_Name']

X = df.drop(columns=['Customer_ID', 'Purchase_Date', 'Purchase_Amount'])
y = df['Purchase_Amount']

# --- Target Encoding ---
target_encoder = ce.TargetEncoder(cols=target_features)
X[target_features] = target_encoder.fit_transform(X[target_features], y)

# --- Preprocesamiento ---
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), onehot_features)
    ],
    remainder='passthrough'
)

# --- División entrenamiento / prueba ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Pipeline Regresión Lineal ---
linear_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

linear_pipeline.fit(X_train, y_train)
y_pred_linear = linear_pipeline.predict(X_test)

# Métricas Regresión Lineal
linear_mae = mean_absolute_error(y_test, y_pred_linear)
linear_mse = mean_squared_error(y_test, y_pred_linear)
linear_rmse = np.sqrt(mean_squared_error(y_test, y_pred_linear))
linear_r2 = r2_score(y_test, y_pred_linear)

print("Regresión Lineal:")
print("MAE:", linear_mae, "MSE:", linear_mse, "RMSE:", linear_rmse, "R²:", linear_r2)

# --- Pipeline Regresión Polinomial ---
poly_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('regressor', LinearRegression())
])

poly_pipeline.fit(X_train, y_train)
y_pred_poly = poly_pipeline.predict(X_test)

# Métricas Regresión Polinomial
poly_mae = mean_absolute_error(y_test, y_pred_poly)
poly_mse = mean_squared_error(y_test, y_pred_poly)
poly_rmse = np.sqrt(mean_squared_error(y_test, y_pred_poly))
poly_r2 = r2_score(y_test, y_pred_poly)

print("\nRegresión Polinomial (grado 2):")
print("MAE:", poly_mae, "MSE:", poly_mse, "RMSE:", poly_rmse, "R²:", poly_r2)

# Validación cruzada para ambos modelos
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores_linear = cross_val_score(linear_pipeline, X, y, cv=kf, scoring="r2")
cv_scores_poly = cross_val_score(poly_pipeline, X, y, cv=kf, scoring="r2")

print("\nValidación cruzada R² - Lineal:", cv_scores_linear, "Promedio:", np.mean(cv_scores_linear))
print("Validación cruzada R² - Polinomial:", cv_scores_poly, "Promedio:", np.mean(cv_scores_poly))


# --- Interpretación de coeficientes del modelo lineal ---
feature_names = preprocessor.get_feature_names_out()
coef = linear_pipeline.named_steps['regressor'].coef_
coef_df = pd.DataFrame({'Feature': feature_names, 'Coefficient': coef})
print("\nCoeficientes del modelo lineal (Top 10):")
print(coef_df.sort_values(by='Coefficient', ascending=False).head(10))

# =============================================
# Sección 5: Métricas de Desempeño
# =============================================

import pandas as pd

# Resultados obtenidos previamente
linear_results = {
    "Modelo": "Regresión Lineal",
    "MAE": linear_mae,
    "MSE": linear_mse,
    "RMSE": linear_rmse,
    "R²": linear_r2
}

poly_results = {
    "Modelo": "Reg. Polinomial (grado 2)",
    "MAE": poly_mae,
    "MSE": poly_mse,
    "RMSE": poly_rmse,
    "R²": poly_r2
}

# Crear DataFrame comparativo
results_df = pd.DataFrame([linear_results, poly_results])

print("\nTabla comparativa de métricas:")
print(results_df)

# =============================================
# Sección 6: Algoritmos de Clasificación
# =============================================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --- Simulación de clasificación con 3 clases ---
# Definir umbrales usando terciles
q1 = y.quantile(0.33)
q2 = y.quantile(0.66)

def categorize(amount):
    if amount < q1:
        return 0  # Bajo
    elif amount < q2:
        return 1  # Medio
    else:
        return 2  # Alto

y_class3 = y.apply(categorize)

# División entrenamiento / prueba
X_train, X_test, y_train_class, y_test_class = train_test_split(X, y_class3, test_size=0.2, random_state=42)

# Pipeline KNN
knn_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('knn', KNeighborsClassifier(n_neighbors=5))
])

# Entrenamiento
knn_pipeline.fit(X_train, y_train_class)

# Predicciones
y_pred_knn = knn_pipeline.predict(X_test)

# Métricas clasificación
acc = accuracy_score(y_test_class, y_pred_knn)
print("Exactitud KNN (3 clases):", acc)
print("\nReporte de clasificación:\n", classification_report(y_test_class, y_pred_knn))

# Matriz de confusión
cm = confusion_matrix(y_test_class, y_pred_knn)
print("\nMatriz de confusión:\n", cm)

# Visualización con heatmap
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0,1,2], yticklabels=[0,1,2])
plt.xlabel("Predicción")
plt.ylabel("Clase Real")
plt.title("Matriz de Confusión KNN (3 clases)")
plt.show()

# =============================================
# Sección 7: Optimización del Modelo
# =============================================

import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import PolynomialFeatures

# --- Ingeniería de características ---
# Interacciones y polinomios de bajo grado
df['Age_Rating'] = df['Age'] * df['Rating']
df['Discount_Month'] = df['Discount_Applied'] * df['Month']

# Polinomio de grado 2 para variables numéricas seleccionadas
poly = PolynomialFeatures(degree=2, include_bias=False)
poly_features = poly.fit_transform(df[['Age','Rating']])
poly_df = pd.DataFrame(poly_features, columns=poly.get_feature_names_out(['Age','Rating']))

# Concatenar nuevas variables al dataset
df = pd.concat([df, poly_df], axis=1)

# Redefinir X e y
X = df.drop(columns=['Customer_ID','Purchase_Date','Purchase_Amount'])
y = df['Purchase_Amount']

# Target Encoding
X[target_features] = target_encoder.fit_transform(X[target_features], y)

# --- Ridge con GridSearchCV ---
ridge_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('ridge', Ridge())
])

ridge_params = {'ridge__alpha': np.logspace(-3, 3, 20)}  # rango amplio
ridge_grid = GridSearchCV(ridge_pipeline, ridge_params, cv=5, scoring='r2')
ridge_grid.fit(X_train, y_train)

print("Mejor alpha Ridge:", ridge_grid.best_params_)
print("Mejor R² Ridge (CV):", ridge_grid.best_score_)

# --- Lasso con GridSearchCV ---
lasso_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('lasso', Lasso(max_iter=5000))
])

lasso_params = {'lasso__alpha': np.logspace(-4, 2, 20)}  # rango amplio
lasso_grid = GridSearchCV(lasso_pipeline, lasso_params, cv=5, scoring='r2')
lasso_grid.fit(X_train, y_train)

print("Mejor alpha Lasso:", lasso_grid.best_params_)
print("Mejor R² Lasso (CV):", lasso_grid.best_score_)

# --- Evaluación en prueba ---
ridge_best = ridge_grid.best_estimator_
lasso_best = lasso_grid.best_estimator_

y_pred_ridge = ridge_best.predict(X_test)
y_pred_lasso = lasso_best.predict(X_test)

print("\nRidge en prueba - MAE:", mean_absolute_error(y_test, y_pred_ridge),
      "RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_ridge)),
      "R²:", r2_score(y_test, y_pred_ridge))

print("\nLasso en prueba - MAE:", mean_absolute_error(y_test, y_pred_lasso),
      "RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lasso)),
      "R²:", r2_score(y_test, y_pred_lasso))

# =============================================
# Sección 8: Algoritmos de Boosting
# =============================================

from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

# --- Gradient Boosting ---
gb_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('gb', GradientBoostingRegressor(random_state=42))
])

gb_params = {
    'gb__n_estimators': [100, 300],
    'gb__learning_rate': [0.05, 0.1],
    'gb__max_depth': [3, 5]
}

gb_grid = GridSearchCV(gb_pipeline, gb_params, cv=5, scoring='r2', n_jobs=-1)
gb_grid.fit(X_train, y_train)
gb_best = gb_grid.best_estimator_
y_pred_gb = gb_best.predict(X_test)

# --- XGBoost ---
xgb_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('xgb', XGBRegressor(random_state=42, n_jobs=-1))
])

xgb_params = {
    'xgb__n_estimators': [100, 300],
    'xgb__learning_rate': [0.05, 0.1],
    'xgb__max_depth': [3, 5]
}

xgb_grid = GridSearchCV(xgb_pipeline, xgb_params, cv=5, scoring='r2', n_jobs=-1)
xgb_grid.fit(X_train, y_train)
xgb_best = xgb_grid.best_estimator_
y_pred_xgb = xgb_best.predict(X_test)

# --- LightGBM ---
lgb_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('lgb', LGBMRegressor(random_state=42))
])

lgb_params = {
    'lgb__n_estimators': [100, 300],
    'lgb__learning_rate': [0.05, 0.1],
    'lgb__max_depth': [3, 5]
}

lgb_grid = GridSearchCV(lgb_pipeline, lgb_params, cv=5, scoring='r2', n_jobs=-1)
lgb_grid.fit(X_train, y_train)
lgb_best = lgb_grid.best_estimator_
y_pred_lgb = lgb_best.predict(X_test)

# --- Comparación de métricas ---
def evaluar_modelo(nombre, y_true, y_pred):
    return {
        "Modelo": nombre,
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R²": r2_score(y_true, y_pred)
    }

resultados = []
resultados.append(evaluar_modelo("Gradient Boosting", y_test, y_pred_gb))
resultados.append(evaluar_modelo("XGBoost", y_test, y_pred_xgb))
resultados.append(evaluar_modelo("LightGBM", y_test, y_pred_lgb))
resultados.append(evaluar_modelo("Ridge", y_test, ridge_best.predict(X_test)))
resultados.append(evaluar_modelo("Lasso", y_test, lasso_best.predict(X_test)))

import pandas as pd
tabla_resultados = pd.DataFrame(resultados)
print(tabla_resultados)
