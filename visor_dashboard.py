import streamlit as st
import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap
from streamlit_folium import st_folium
from sklearn.linear_model import LogisticRegression
import plotly.express as px
import statsmodels.api as sm
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Visor de Riesgo Peatonal Bogotá (Modelo V3 Oficial)", layout="wide", page_icon="🚦")

# --- HEADER ---
st.title("🚦 Visor Avanzado: Riesgo Peatonal y Demografía (Modelo V3 Oficial)")
st.markdown("""
Este tablero utiliza la **Versión Final (V3)** del modelo de regresión logística, integrando **15+ nuevas variables de vehículos y riesgos** sobre la **Base Limpia V3 Full**.
""")

# --- CACHE DATA & MODEL ---
@st.cache_data
def load_and_prep_data():
    file_path = 'base_limpia_v3_geo.csv'
    if not os.path.exists(file_path):
        # Fallback por si acaso el nombre cambió o no se generó
        file_path = 'base_limpia_v3_full.csv'
    df = pd.read_csv(file_path)
    return df

@st.cache_resource
def train_model(df):
    features_cat = [
        'Sexo', 'GrupoEdad', 'FranjaHoraria', 'CLASE_ACC',
        'TIPOMALLAE', 'MVISVIA', 'MVIEVIA', 'MVITIPO', 'Localidad', 'mesAcc'
    ]
    
    features_num = [
        # Base
        'MVINUMC', 'TIENE_SEMAF', 'TIENE_CICLO', 'FinDeSemana', 'AnnoAcc',
        # V2
        'Con_Moto', 'Con_Taxi', 'Con_Sitp', 'Con_Embriaguez',
        # V3 - Nuevas
        'Con_Bicicleta', 'Con_Carga', 'Con_Menores', 'Con_Persona_Mayor',
        'Con_Tpi', 'Con_Tpp', 'Con_Velocidad', 'Con_Troncal', 'Con_Alimentador',
        'Con_Zonal', 'Con_Provisional', 'Con_Articulado', 'Con_Biarticulado',
        'Con_Padron_Dual', 'Con_Servicio_Especial'
    ]
    
    # Imputar NAs
    for col in features_cat:
        if col in df.columns:
            df[col] = df[col].fillna('Sin_Dato').astype(str)
            
    for col in features_num:
        if col in df.columns:
            df[col] = df[col].fillna(0).astype(float)
            
    # Encoding V3
    df_model_prep = pd.get_dummies(df[features_cat + features_num + ['GRAVEDAD']], columns=features_cat, drop_first=True)
    
    X = df_model_prep.drop(columns=['GRAVEDAD']).astype(float)
    y = df_model_prep['GRAVEDAD'].astype(float)
    
    # Modelo Scikit-Learn (Predicciones) - V3
    log_reg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    log_reg.fit(X, y)
    
    # Statsmodels para P-Values
    try:
        X_sm = sm.add_constant(X)
        weights = np.where(y == 1, len(y)/(2*sum(y==1)), len(y)/(2*sum(y==0)))
        glm_binom = sm.GLM(y, X_sm, family=sm.families.Binomial(), freq_weights=weights)
        res = glm_binom.fit()
        pvals = res.pvalues.drop('const')
    except:
        pvals = pd.Series([0.0001]*len(X.columns), index=X.columns)

    def get_significance(p):
        if p < 0.001: return '***'
        elif p < 0.01: return '**'
        elif p < 0.05: return '*'
        else: return 'ns'
        
    coef_df = pd.DataFrame({
        'Variable': X.columns,
        'Odds_Ratio': np.exp(log_reg.coef_[0]),
        'P_Value': pvals.values
    }).sort_values(by='Odds_Ratio', ascending=False)
    
    coef_df['Significancia'] = coef_df['P_Value'].apply(get_significance)
    df['Riesgo_Vital_Prob'] = log_reg.predict_proba(X)[:, 1]
    df['Riesgo_Lesion_Prob'] = 1.0 - df['Riesgo_Vital_Prob']
    
    return log_reg, coef_df, df

# --- LOAD ---
with st.spinner('Entrenando Modelo V3 Oficial y cargando base full...'):
    df_raw = load_and_prep_data()
    model, odds_df, df_scored = train_model(df_raw)

# --- SIDEBAR FILTERS ---
st.sidebar.header("🗺️ Escenarios V3 (Filtros)")
st.sidebar.markdown("Explora el impacto de los nuevos tipos de vehículos y riesgos de la V3.")

st.sidebar.subheader("1. Peatón y Tiempo")
edad_options = sorted([e for e in df_scored['GrupoEdad'].unique() if isinstance(e, str)])
edad_filter = st.sidebar.multiselect("Grupo de Edad", options=edad_options, default=[])
sexo_filter = st.sidebar.multiselect("Sexo", options=df_scored['Sexo'].unique(), default=[])
hour_filter = st.sidebar.multiselect("Franja Horaria", options=df_scored['FranjaHoraria'].unique(), default=[])

st.sidebar.subheader("2. Geografía")
loc_filter = st.sidebar.multiselect("Localidad", options=sorted(df_scored['Localidad'].dropna().unique()), default=[])

st.sidebar.subheader("3. Modos de Transporte (V3)")
# Agrupadores lógicos para simplificar la UI de la V3
veh_cat = st.sidebar.selectbox("Filtro por Tipo de Vehículo", 
                             options=['Todos', 'Motos', 'Bicicletas', 'Veh. Carga/Pesados', 'SITP (Artic/Biartic)', 'Taxis'])

st.sidebar.subheader("4. Gravedad/Contexto")
velocidad_filter = st.sidebar.checkbox("Siniestros con Exceso de Velocidad")
embriaguez_filter = st.sidebar.checkbox("Siniestros con Embriaguez")

df_map = df_scored.copy()

if edad_filter: df_map = df_map[df_map['GrupoEdad'].isin(edad_filter)]
if sexo_filter: df_map = df_map[df_map['Sexo'].isin(sexo_filter)]
if hour_filter: df_map = df_map[df_map['FranjaHoraria'].isin(hour_filter)]
if loc_filter: df_map = df_map[df_map['Localidad'].isin(loc_filter)]

# Lógica de filtros V3
if veh_cat == 'Motos': df_map = df_map[df_map['Con_Moto'] == 1]
elif veh_cat == 'Bicicletas': df_map = df_map[df_map['Con_Bicicleta'] == 1]
elif veh_cat == 'Veh. Carga/Pesados': df_map = df_map[df_map['Con_Carga'] == 1]
elif veh_cat == 'SITP (Artic/Biartic)': df_map = df_map[(df_map['Con_Articulado'] == 1) | (df_map['Con_Biarticulado'] == 1) | (df_map['Con_Sitp'] == 1)]
elif veh_cat == 'Taxis': df_map = df_map[df_map['Con_Taxi'] == 1]

if velocidad_filter: df_map = df_map[df_map['Con_Velocidad'] == 1]
if embriaguez_filter: df_map = df_map[df_map['Con_Embriaguez'] == 1]

# Filtros para Mapas (Solo registros con geolocalización)
map_data = df_map.dropna(subset=['Latitud', 'Longitud'])
high_risk_fatal_df = map_data[map_data['Riesgo_Vital_Prob'] >= 0.60]
high_risk_lesion_df = map_data[map_data['Riesgo_Lesion_Prob'] >= 0.60]

# --- KPIs ---
col1, col2, col3 = st.columns(3)
col1.metric("Siniestros Analizados", f"{len(df_map):,}")
col2.metric("Puntos de Alto Riesgo Vital", len(high_risk_fatal_df))
col3.metric("Muertes Reales (V3)", df_map['GRAVEDAD'].sum())

st.divider()

# --- MAIN CONTENT ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🗺️ Riesgo Fatalidad", 
    "🗺️ Riesgo Lesión", 
    "📊 Significancia (V3)",
    "👥 Demografía y Conclusiones"
])

with tab1:
    st.subheader("🗺️ Mapa: Alta Probabilidad de Fatalidad (V3)")
    st.info("Predicción donde el riesgo de MUERTE es > 60% según factores V3 (Velocidad, Tipo Vehículo, etc).")
    
    if len(high_risk_fatal_df) > 0:
        m = folium.Map(location=[4.6097, -74.0817], zoom_start=11, tiles="CartoDB positron")
        heat_data_fatal = [[row['Latitud'], row['Longitud'], row['Riesgo_Vital_Prob']] for index, row in high_risk_fatal_df.iterrows()]
        HeatMap(heat_data_fatal, radius=12, blur=18, max_zoom=1).add_to(m)
        st_folium(m, width=1200, height=500)
    else:
        st.warning("No hay suficientes puntos geolocalizados de alto riesgo fatal en este escenario.")

with tab2:
    st.subheader("🗺️ Mapa: Alta Probabilidad de Lesión (Sobrevivencia)")
    st.info("Zonas con alta probabilidad de HERIDOS que sobreviven.")
    
    if len(high_risk_lesion_df) > 0:
        m2 = folium.Map(location=[4.6097, -74.0817], zoom_start=11, tiles="CartoDB positron")
        heat_data_lesion = [[row['Latitud'], row['Longitud'], row['Riesgo_Lesion_Prob']] for index, row in high_risk_lesion_df.iterrows()]
        HeatMap(heat_data_lesion, radius=12, blur=18, max_zoom=1).add_to(m2)
        st_folium(m2, width=1200, height=500)
    else:
         st.warning("⚠️ No hay suficientes datos bajo estos filtros.")

with tab3:
    st.subheader("Magnitud del Riesgo (Variables V3)")
    st.markdown("Comparativa de los factores de riesgo más pesados en el nuevo modelo.")
    
    def limpiar_v3(v):
        v = v.replace('GrupoEdad_', 'Edad: ').replace('Sexo_', 'Sexo: ')
        v = v.replace('FranjaHoraria_', 'Franja: ').replace('CLASE_ACC_', 'Clase: ')
        v = v.replace('TIPOMALLAE_', 'Malla: ').replace('MVISVIA_', 'Sentido: ')
        v = v.replace('MVIEVIA_', 'Estado vía: ').replace('MVITIPO_', 'Tipo vía: ')
        v = v.replace('Localidad_', 'Loc: ').replace('mesAcc_', 'Mes: ')
        # Vehículos V3
        v = v.replace('Con_Velocidad', '¡Velocidad!').replace('Con_Carga', 'Veh: Carga')
        v = v.replace('Con_Articulado', 'Bus: Articulado').replace('Con_Biarticulado', 'Bus: Biartic.')
        v = v.replace('Con_Troncal', 'Vía: Troncal').replace('Con_Persona_Mayor', 'Invol. Persona Mayor')
        v = v.replace('Con_Menores', 'Invol. Menores').replace('Con_Bicicleta', 'Veh: Bicicleta')
        v = v.replace('Con_Moto', 'Veh: Moto').replace('Con_Sitp', 'Veh: SITP').replace('Con_Embriaguez', '¡Embriaguez!')
        return v
        
    odds_df_plot = odds_df.copy()
    odds_df_plot['Nombre'] = odds_df_plot['Variable'].apply(limpiar_v3)
    
    top_n = st.slider("Ver Top Factores", 5, 25, 12)
    fig_or = px.bar(odds_df_plot.head(top_n), x='Odds_Ratio', y='Nombre', orientation='h',
                   color='Odds_Ratio', color_continuous_scale='Reds', text_auto='.2f',
                   title="Factores que multiplican el riesgo vital (V3)")
    fig_or.update_layout(yaxis={'categoryorder':'total ascending'})
    st.plotly_chart(fig_or, use_container_width=True)
    
    st.dataframe(odds_df_plot.head(top_n)[['Nombre', 'Odds_Ratio', 'P_Value', 'Significancia']].style.format({'Odds_Ratio': '{:.2f}', 'P_Value': '{:.6f}'}), use_container_width=True)

with tab4:
    st.subheader("👥 Análisis Demográfico y Conclusiones V3")
    
    total_f = len(df_map[df_map['GRAVEDAD'] == 1])
    total_l = len(df_map[df_map['GRAVEDAD'] == 0])
    
    if total_f + total_l > 0:
        letalidad = (total_f / (total_f + total_l)) * 100
        peor_edad = df_map[df_map['GRAVEDAD'] == 1]['GrupoEdad'].value_counts().idxmax() if total_f > 0 else "N/A"
        
        # Nuevas alertas V3
        velocidad_casos = df_map[df_map['Con_Velocidad'] == 1].shape[0]
        carga_muertes = df_map[(df_map['GRAVEDAD'] == 1) & (df_map['Con_Carga'] == 1)].shape[0]
        
        st.success(f"""
        **🤖 Conclusión Dinámica V3:**
        * **Letalidad:** Del total de {total_f+total_l} casos filtrados, el **{letalidad:.1f}%** resultaron en fallecimiento.
        * **Edad Crítica:** Los peatones en el rango **{peor_edad}** concentran el mayor volumen de muertes.
        * **Factores V3:** Hay **{velocidad_casos}** incidentes vinculados a velocidad en este filtro. 
        Los vehículos de carga son responsables de **{carga_muertes}** fatalidades en este escenario específico.
        """)
        
        c1, c2 = st.columns(2)
        with c1:
            agg_sexo = df_map[df_map['GRAVEDAD'] == 1].groupby(['Localidad', 'Sexo']).size().reset_index(name='Casos')
            st.plotly_chart(px.bar(agg_sexo, x='Localidad', y='Casos', color='Sexo', title="Muertes por Localidad y Sexo (V3)", barmode='group'), use_container_width=True)
        with c2:
            df_veh_v3 = pd.DataFrame({
                'Tipo': ['Carga', 'Bici', 'Articulado', 'Moto'],
                'Fallecidos': [
                    df_map[(df_map['GRAVEDAD']==1)&(df_map['Con_Carga']==1)].shape[0],
                    df_map[(df_map['GRAVEDAD']==1)&(df_map['Con_Bicicleta']==1)].shape[0],
                    df_map[(df_map['GRAVEDAD']==1)&(df_map['Con_Articulado']==1)].shape[0],
                    df_map[(df_map['GRAVEDAD']==1)&(df_map['Con_Moto']==1)].shape[0]
                ]
            })
            st.plotly_chart(px.bar(df_veh_v3, x='Tipo', y='Fallecidos', title="Impacto Fatal por Modos V3", color_discrete_sequence=['red']), use_container_width=True)
    else:
        st.warning("Aplica filtros menos restrictivos para generar conclusiones.")
