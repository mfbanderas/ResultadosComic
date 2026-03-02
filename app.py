# streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import chi2_contingency

# ==========================================
# CONFIGURACIÓN DE LA PÁGINA
# ==========================================
st.set_page_config(page_title="Dashboard: Situación en el Cómic", layout="wide", initial_sidebar_state="expanded")

# ==========================================
# PALETA DE COLORES "LIBRO BLANCO"
# ==========================================
# Tonos elegantes, institucionales, de alto contraste para buena legibilidad
colores_libro_blanco = ['#E63946', '#F4A261', '#E9C46A', '#2A9D8F', '#264653', '#457B9D', '#1D3557', '#8D99AE', '#B5838D', '#FFB703']
color_principal = '#E63946'

# ==========================================
# 1. CARGA Y LIMPIEZA DE DATOS
# ==========================================
@st.cache_data
def cargar_datos():
    df = pd.read_csv("results-survey1.csv", sep=";")
    
    # Limpieza de datos (quitar espacios residuales)
    cols_to_clean = df.select_dtypes(include=['object']).columns
    for col in cols_to_clean:
        df[col] = df[col].astype(str).str.replace('\xa0', ' ').str.strip()
        df[col] = df[col].replace('nan', np.nan)
        
    # Orden lógico de las categorías (De Mayor/Mejor a Menor/Peor)
    orden_categorias = {
        'E5': ['Sí, siempre', 'Sí, regularmente', 'Sí, frecuentemente', 'Sí, raramente', 'No'],
        'E6': ['Completamente: Recae exclusivamente en mí.', 'Mayoritariamente: Yo asumo la mayor parte de la carga.', 'Compartida: El reparto es equitativo', 'Ligeramente: Mi carga es secundaria', 'Mínimamente: En casos muy puntuales', 'No aplica'],
        'C4': ['Más de 40.000 €', 'Entre 25.001 € y 40.000 €', 'Entre el SMI y 25.000 €', 'Entre 5.001 € y el Salario Mínimo Interprofesional (aprox. 15.876 €)', 'Menos de 5.000 €'],
        'C3': ['Plenamente estable: Vivo exclusivamente y de forma estable de mi actividad profesional en el cómic.', 'Viable con apoyos: Vivo mayoritariamente del cómic, aunque realizo colaboraciones externas ocasionales.', 'Inestable: Reparto mi tiempo entre el cómic y otras actividades para alcanzar el ingreso mínimo.', 'Muy precaria: El cómic es una actividad secundaria, necesito otros trabajos constantes para subsistir.', 'Inviable: Mis ingresos dependo totalmente de otros trabajos o apoyos.'],
        'E4': ['Limita totalmente', 'Limita bastante', 'Limita moderadamente', 'Limita muy poco', 'No limita en absoluto'],
        'H5': ['Constantemente: He tenido que rechazar prácticamente todas las ofertas.', 'Frecuentemente: He rechazado la mayoría de las ofertas.', 'Ocasionalmente: He rechazado aproximadamente la mitad de las ofertas.', 'Rara vez: He rechazado menos de una cuarta parte de las ofertas.', 'Nunca: He aceptado todas las ofertas recibidas.'],
        'A7': ['Otro', 'Divulgadora / Crítica', 'Promotora / Comisaria o gestora cultural', 'Librera', 'Editora / Responsable editorial', 'Maquetista', 'Diseñadora gráfica', 'Traductora', 'Rotulista', 'Colorista', 'Guionista', 'Autora integral', 'Dibujante / Ilustradora'],
        'A8': ['Ninguno', 'Otro', 'Redactora', 'Divulgadora / Crítica', 'Promotora / Comisaria o gestora cultural', 'Librera', 'Editora / Responsable editorial', 'Maquetista', 'Diseñadora gráfica', 'Traductora', 'Rotulista', 'Colorista', 'Guionista', 'Autora integral', 'Dibujante / Ilustradora'],
        'C1': ['Siempre (100% de mis trabajos)', 'Frecuentemente (61-99%)', 'Ocasionalmente (31- 60%)', 'Raramente (menos del 30%)', 'Nunca'],
        'A9': ['Asalariada con contrato indefinido', 'Asalariada con contrato temporal', 'Autónoma con clientes habituales', 'Freelance / Por proyectos puntuales', 'Sin actividad remunerada en el sector'],
        'D2': ['Constantemente/siempre', 'Frecuentemente (más de 3 veces al año)', 'Ocasionalmente (1-3 veces al año)', 'Raramente (menos de una vez al año)', 'Nunca'],
        'A10': ['Más de 15 años', '11-15 años', '6-10 años', '2-5 años', 'Menos de 2 años'],
        'A2': ['Otro', 'Persona no binaria', 'Mujer'],
        'F1': ['Constantemente / En múltiples ocasiones', 'Frecuentemente', 'Ocasionalmente', 'Raramente', 'Nunca'],
        'F2': ['Constantemente / En múltiples ocasiones', 'Frecuentemente', 'Ocasionalmente', 'Raramente', 'Nunca'],
        'C2': ['Muy frecuentemente', 'Frecuentemente', 'Ocasionalmente', 'Raramente', 'Nunca'],
        'F3': ['Barreras insuperables', 'Barreras significativas', 'Barreras moderadas', 'Barreras mínimas', 'No percibo barreras'],
        'F4': ['Sesgos muy acentuados y sistemáticos', 'Sesgos claros/evidentes', 'Sesgos moderados', 'Sesgos muy leves', 'No hay sesgos'],
        'G2': ['Vinculación muy alta: Soy miembro y participo activamente (cargos de representación, grupos de trabajo o comisiones).', 'Vinculación alta: Soy miembro y participo de forma puntual en actividades o asambleas.', 'Vinculación moderada: Soy miembro, pero mi participación es nula o muy escasa.', 'Vinculación muy baja: Conozco su existencia, pero no soy miembro ni participo.', 'Ninguna vinculación: No formo parte de ninguna estructura asociativa.'],
        'F2a': ['Denuncié formalmente (recursos humanos, instituciones, vía legal)', 'Comunicación informalmente (compañeros, redes sociales, entorno directo)', 'Intenté denunciar, pero no supe cómo hacerlo / no encontré canales', 'No denuncié por temor a represalias o medio a consecuencias', 'No denuncié por decisión propia (no lo consideré o preferí no hacerlo)', 'No aplica/Prefiero no responder'],
        'F2b': ['Respuesta adecuada', 'Respuesta insuficiente', 'Respuesta muy inadecuada', 'No recibí respuesta', 'No aplica/Prefiero no responder'],
        'D3': ['Influye totalmente', 'Influye bastante', 'Influye moderadamente', 'Influye muy poco', 'No influye en absoluto'],
        'E1': ['Constantemente / Siempre: (Representa un estado crónico o diario)', 'Frecuentemente: (Es una situación habitual o recurrente).', 'Ocasionalmente: (Sucede a veces, pero no es la tónica general).', 'Raramente: (Situaciones muy aisladas o excepcionales).', 'Nunca: (Representa la ausencia total de estos síntomas).', 'No sé/Prefiero no contestar'],
        'H2': ['Más de 10 proyectos', '6-10 proyectos', '3-5 proyectos', '1-2 proyectos', 'Ninguno'],
        'K3': ['Muy optimista (Lo veo viable y seguro)', 'Optimista', 'Incertidumbre / Neutro', 'Pesimista', 'Muy Pesimista (Lo veo imposible)'],
        'B2': ['Ha mejorado significativamente', 'Ha mejorado ligeramente', 'Se ha mantenido igual', 'Ha empeorado ligeramente', 'Ha empeorado significativamente'],
        'J11': ['Total (Impongo mis condiciones)', 'Alta', 'Media', 'Baja', 'Nula (Acepto condiciones impuestas)'],
        'J12': ['Siempre (Blindaje total)', 'Frecuentemente', 'A veces', 'Raramente', 'Nunca'],
        'J13': ['Totalmente (Libertad absoluta)', 'Bastante', 'Parcialmente', 'Poco', 'Nada (Presión constante)'],
        'J21': ['Total', 'Alta', 'Media', 'Baja', 'Nula'],
        'J22': ['Suficiente', 'Parcialmente suficiente', 'Insuficiente', 'Muy Insuficiente'],
        'J23': ['Totalmente respetada', 'Muy respetada', 'Parcialmente respetada', 'Poco respetada', 'Nada respetada']
    }

    for col, categorias in orden_categorias.items():
        if col in df.columns:
            df[col] = pd.Categorical(df[col], categories=categorias, ordered=True)
            
    return df, orden_categorias

df, orden_categorias = cargar_datos()

# Traductor de códigos a nombres reales y entendibles para el público general
nombres_preguntas = {
    'A1': 'Rango de Edad', 'A3': 'Nivel de Estudios Alcanzado', 'A5': 'Provincia de Residencia',
    'E5': '¿Se encarga de tareas de cuidados familiares?', 'E6': 'Carga de Cuidados Asumida',
    'C4': 'Ingresos Netos Anuales (Solo Cómic)', 'C3': 'Viabilidad Económica para Subsistir',
    'E4': 'Limitación a la Capacidad Creativa', 'H5': 'Frecuencia de Rechazo de Proyectos',
    'A7': 'Rol Principal en la Industria', 'A8': 'Segundo Rol (Pluriactividad)',
    'C1': 'Trabajo Sin Contrato Formal', 'A9': 'Situación Laboral Predominante', 
    'D2': 'Frecuencia de Impagos o Retrasos', 'A10': 'Años de Experiencia en el Sector', 
    'A2': 'Identidad de Género', 'F1': 'Incidencia de Mansplaining', 
    'F2': 'Frecuencia de Acoso y Discriminación', 'A4': 'Nacionalidad y Residencia', 
    'C2': 'Exposición a Prácticas Abusivas', 'F3': 'Barreras para Puestos de Decisión', 
    'F4': 'Percepción de Sesgos Machistas', 'G2': 'Nivel de Vinculación a Asociaciones', 
    'F2a': 'Acción de Denuncia tras un Abuso', 'F2b': 'Calidad de la Respuesta Institucional', 
    'D3': 'Impacto de la Precariedad Económica', 'E1': 'Afección a la Salud Mental', 
    'H2': 'Volumen de Proyectos Ofrecidos', 'K3': 'Optimismo a 5 Años Vista', 
    'B2': 'Percepción sobre la Mejora del Sector',
    'I1[1]': 'Regulación: Tarifas Mínimas', 'I1[2]': 'Estabilidad: Garantía de Contratos',
    'I1[3]': 'Seguridad: Protocolos Contra Acoso', 'I1[4]': 'Conciliación: Apoyo a Cuidados',
    'I1[5]': 'Salud: Bajas Remuneradas', 'I1[6]': 'Visibilidad: Paridad en Jurados',
    'I1[7]': 'Economía: Incentivos y Becas', 'I1[8]': 'Comunidad: Redes y Mentoría',
    'J11': 'Capacidad Real de Negociación', 'J12': 'Nivel de Blindaje de Derechos',
    'J13': 'Libertad Artística (Sin Presión Comercial/Género)', 'J21': 'Independencia Comercial y Editorial',
    'J22': 'Recursos Materiales y Económicos Disponibles', 'J23': 'Nivel de Autoridad Respetada',
    'J24': 'Acción Prioritaria para Visibilidad', 'J31': 'Dificultad de Suministro en Librerías'
}

# ==========================================
# 2. FUNCIONES DE ANÁLISIS Y GRÁFICOS
# ==========================================
def grafico_univariado(df, var, titulo):
    if var not in df.columns: return
    df_clean = df[var].dropna()
    if df_clean.empty: return
    
    counts = df_clean.value_counts(normalize=True).reset_index()
    counts.columns = [var, 'Porcentaje']
    counts['Porcentaje'] = counts['Porcentaje'] * 100
    
    if var in orden_categorias:
        counts[var] = pd.Categorical(counts[var], categories=orden_categorias[var], ordered=True)
        counts = counts.sort_values(var)
    else:
        counts = counts.sort_values('Porcentaje', ascending=True)

    fig = px.bar(
        counts, x='Porcentaje', y=var, orientation='h', 
        text=counts['Porcentaje'].apply(lambda x: f'{x:.1f}%'),
        color_discrete_sequence=[color_principal] 
    )
    # Título más estético dentro del layout del gráfico
    fig.update_layout(
        title=dict(text=titulo, font=dict(size=20, color='#264653')),
        xaxis_title="Porcentaje de Respuestas (%)", yaxis_title="", 
        height=450, font=dict(size=14, color='#333333'),
        margin=dict(l=20, r=20, t=70, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)

def analizar_cruce(df, var1, var2, titulo_grafico):
    df_clean = df[[var1, var2]].dropna()
    if df_clean.empty: return

    nombre_var1 = nombres_preguntas.get(var1, var1)
    nombre_var2 = nombres_preguntas.get(var2, var2)

    crosstab_abs = pd.crosstab(df_clean[var1], df_clean[var2])
    if crosstab_abs.empty or crosstab_abs.size == 0: return
        
    chi2, p, _, _ = chi2_contingency(crosstab_abs)
    crosstab_prop = pd.crosstab(df_clean[var1], df_clean[var2], normalize='index') * 100
    crosstab_visual = crosstab_prop.round(1).astype(str) + '%'
    
    # Textos más claros para lectura general
    significancia = "Sí, existe una relación estadísticamente significativa" if p < 0.05 else "No existe una relación estadística concluyente"
    
    # Título Principal del Cruce (Muy estético)
    st.markdown(f"""
        <div style='background-color: #F8F9FA; padding: 20px; border-left: 5px solid #E63946; border-radius: 5px;'>
            <h2 style='color: #1D3557; margin-top: 0px; margin-bottom: 10px;'>{titulo_grafico}</h2>
            <p style='color: #457B9D; font-size: 16px; margin: 0;'><b>Cruzando variables:</b> <i>{nombre_var1}</i> <b>X</b> <i>{nombre_var2}</i></p>
        </div>
    """, unsafe_allow_html=True)
    
    # Tabla de datos
    tabla = go.Figure(data=[go.Table(
        header=dict(values=[nombre_var1] + list(crosstab_visual.columns), 
                    fill_color='#457B9D', align='left', 
                    font=dict(color='white', size=14, weight='bold')),
        cells=dict(values=[crosstab_visual.index.tolist()] + [crosstab_visual[col].tolist() for col in crosstab_visual.columns],
                   fill_color='#F1FAEE', align='left', height=35, font=dict(color='#1D3557', size=13))
    )])
    altura_tabla = max(200, 45 * len(crosstab_visual.index) + 60) 
    tabla.update_layout(margin=dict(t=10, b=0, l=0, r=0), height=altura_tabla)
    st.plotly_chart(tabla, use_container_width=True)

    # Gráfico de Barras Apiladas
    df_plot = crosstab_prop.reset_index().melt(id_vars=var1, value_name='Porcentaje', var_name=var2)
    fig = px.bar(
        df_plot, x=var1, y='Porcentaje', color=var2, 
        labels={var1: nombre_var1, var2: nombre_var2},
        text=df_plot['Porcentaje'].apply(lambda x: f'{x:.1f}%' if x > 4 else ''), 
        color_discrete_sequence=colores_libro_blanco,
        category_orders={var1: orden_categorias.get(var1, []), var2: orden_categorias.get(var2, [])}
    )
    
    fig.update_layout(
        barmode='stack', yaxis_title="Porcentaje de Respuestas (%)", xaxis_title="",
        height=700, font=dict(size=14, color='#333333'),
        legend=dict(title=dict(text=f"<b>Leyenda: {nombre_var2}</b>", font=dict(size=14)), 
                    orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        margin=dict(t=30, b=150, l=0, r=0)
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Conclusión estadística suave
    st.markdown(f"<p style='text-align: right; color: #8D99AE; font-size: 13px;'><i>Nota Estadística: {significancia} (Valor p = {p:.4f})</i></p>", unsafe_allow_html=True)
    st.markdown("<br><hr style='border: 1px dashed #B5838D;'><br>", unsafe_allow_html=True) # Separador final del bloque

# ==========================================
# 3. INTERFAZ Y NAVEGACIÓN
# ==========================================
st.sidebar.title("Índice del Estudio")
st.sidebar.markdown("Navegue por las distintas secciones del informe interactivo:")

seccion = st.sidebar.radio("", 
                           ["FASE 1: Fotografía Base (Univariado)", 
                            "FASE 2: Análisis de Desigualdades (Por Bloques)"])

st.sidebar.markdown("---")
st.sidebar.info("💡 **Guía de lectura:**\nLos gráficos están optimizados con letras grandes y colores accesibles para una lectura cómoda.")

# ----------------------------------------
# FASE 1: FOTOGRAFÍA BASE
# ----------------------------------------
if seccion == "FASE 1: Fotografía Base (Univariado)":
    st.title("FASE 1: Fotografía Base del Sector")
    st.markdown("### Análisis Descriptivo General")
    st.write("Esta sección muestra los resultados generales de las personas encuestadas. Navegue por las pestañas para explorar diferentes áreas.")
    
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["👥 Sociodemográfico", "💼 Roles y Perfiles", "💰 Ingresos", "⚠️ Violencias", "🚨 Urgencias"])
    
    with tab1:
        grafico_univariado(df, 'A1', 'Distribución por Rangos de Edad')
        grafico_univariado(df, 'A2', 'Identidad de Género de la Muestra')
        grafico_univariado(df, 'A3', 'Nivel de Estudios Alcanzado')
        grafico_univariado(df, 'A5', 'Provincia de Residencia Principal')
    with tab2:
        grafico_univariado(df, 'A7', 'Rol Principal en la Industria del Cómic')
        grafico_univariado(df, 'A8', 'Segundo Rol Asumido (Pluriactividad en el Sector)')
    with tab3:
        grafico_univariado(df, 'C3', '¿Es viable económicamente vivir del cómic?')
        grafico_univariado(df, 'C4', 'Nivel de Ingresos Netos Anuales generados por el Cómic')
    with tab4:
        grafico_univariado(df, 'F1', 'Incidencia y Frecuencia de Mansplaining')
        grafico_univariado(df, 'F2', 'Frecuencia de Acoso y Discriminación Estructural')
        grafico_univariado(df, 'E1', 'Afección del Trabajo a la Salud Mental')
    with tab5:
        st.subheader("Ranking de Medidas Consideradas Urgentes")
        st.write("Proporción de profesionales que han marcado como *alta prioridad* cada una de las siguientes medidas políticas y sectoriales.")
        cols_i1 = [col for col in df.columns if 'I1[' in col]
        for col in cols_i1:
            grafico_univariado(df, col, nombres_preguntas.get(col, f'Urgencia: {col}'))

# ----------------------------------------
# FASE 2: DESIGUALDADES AGRUPADAS
# ----------------------------------------
elif seccion == "FASE 2: Análisis de Desigualdades (Por Bloques)":
    st.title("FASE 2: Análisis de Desigualdades")
    st.markdown("""
    En esta fase cruzamos variables para entender las causas y consecuencias de los problemas del sector.  
    **Por favor, seleccione un bloque temático a continuación para desplegar todo el análisis conjunto.**
    """)
    
    # Diccionario de Bloques Temáticos agrupados para el usuario
    bloques_fase2 = {
        "A. La 'Penalización' de los Cuidados Familiares": [
            ('E5', 'C4', 'Impacto de la Carga de Cuidados en los Ingresos Anuales'),
            ('E5', 'C3', 'Efecto de los Cuidados en la Viabilidad de Subsistencia'),
            ('E6', 'C4', 'Proporción de Carga de Cuidados Asumida vs. Ingresos Netos'),
            ('E5', 'E4', 'Efecto de los Cuidados en la Capacidad Creativa'),
            ('E5', 'H5', 'Rechazo Obligado de Proyectos por Responsabilidades de Cuidado')
        ],
        "B. Precarización Estructural, Contratos e Ingresos": [
            ('A7', 'C3', 'Jerarquía Económica: Profesiones con Mayor Viabilidad Económica'),
            ('A7', 'C4', 'Brecha Salarial por Oficios: Rol Principal vs. Ingresos Netos'),
            ('C1', 'C4', 'Pobreza Laboral: Trabajo sin Contratos Formales vs. Ingresos Anuales'),
            ('A9', 'D2', 'Desprotección Laboral: Tipo de Contratación vs. Sufrimiento de Impagos'),
            ('A10', 'C1', 'Cronificación: ¿Los Acuerdos Verbales desaparecen con la Experiencia?'),
            ('A10', 'D2', 'Derecho de Piso: ¿La Frecuencia de Impagos se reduce con los años?')
        ],
        "C. Interseccionalidad, Violencias Machistas y Sesgos": [
            ('A2', 'F1', 'Brecha de Género: Quiénes sufren más Mansplaining en su Profesión'),
            ('A2', 'F2', 'Discriminación y Acoso Directo Según la Identidad de Género'),
            ('A4', 'C2', 'Vulnerabilidad por Origen: Nacionalidad vs. Prácticas Abusivas'),
            ('A4', 'F3', 'Barreras Estructurales Experimentadas según el País de Origen'),
            ('A7', 'F4', 'La Visión de los Oficios: Percepción de Sesgos Machistas por Rol'),
            ('A7', 'F3', 'Techo de Cristal: Diferencias en Barreras Percibidas según el Rol Principal')
        ],
        "D. Asociacionismo y Efectos del Agotamiento (Burnout)": [
            ('G2', 'F2a', 'El Escudo del Asociacionismo: Efecto de las Redes a la hora de Denunciar'),
            ('G2', 'F2b', 'Respaldos Institucionales: Calidad de Respuesta ante Denuncias por Vinculación'),
            ('D3', 'E1', 'El Coste del Burnout: Cómo la Precariedad Afecta la Salud Mental'),
            ('H5', 'E1', 'Estrés y Saturación: Rechazo de Proyectos y su Impacto Psicológico')
        ],
        "E. Desilusión, Expectativas y Geografía": [
            ('A5', 'H2', 'Centralismo Editorial: Oferta de Proyectos según la Provincia de Residencia'),
            ('A10', 'K3', 'El Ciclo de la Desilusión: Optimismo sobre el Futuro según los Años de Experiencia'),
            ('A10', 'B2', 'Visión Histórica: ¿Ha mejorado la situación de las mujeres a ojos de las veteranas?'),
            ('A2', 'K3', 'Expectativas de Supervivencia en el Sector según la Identidad de Género'),
            ('A2', 'B2', 'Brecha de Percepción sobre la Evolución del Sector según el Género')
        ],
        "F. Análisis Específico de Oficios (Creadoras, Libreras, Gestión)": [
            ('A7', 'A8', 'Mapa de la Pluriactividad Obligatoria (Rol Principal vs. Rol Secundario)'),
            ('A7', 'J11', 'Fuerza Negociadora de Tarifas y Plazos según la Profesión'),
            ('A10', 'J11', 'El Peso de la Trayectoria en la Capacidad de Imponer Condiciones de Trabajo'),
            ('A2', 'J11', 'Brecha de Género en la Capacidad Negociadora Comercial'),
            ('A7', 'J12', 'Blindaje de Derechos de Autoría y Cobros según la Profesión Ejercedora'),
            ('A2', 'J13', 'Presiones Comerciales sobre la Libertad Artística según Género'),
            ('A7', 'J21', 'Independencia Comercial para Tomar Decisiones Editoriales'),
            ('A7', 'J22', 'Disponibilidad de Recursos Presupuestarios y Personales por Área'),
            ('A2', 'J23', 'Autoridad Profesional y Cuestionamiento según la Identidad de Género'),
            ('A5', 'J31', 'Distribución: Dificultad para Mantener Fondo Bibliográfico de Autoras por Provincia')
        ]
    }
    
    st.markdown("### 📚 Seleccione un Bloque Temático")
    bloque_seleccionado = st.selectbox(
        "",
        list(bloques_fase2.keys()),
        help="Al seleccionar un bloque, se desplegarán todos los gráficos de ese tema."
    )
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Renderizar todos los cruces del bloque seleccionado en conjunto
    cruces_del_bloque = bloques_fase2[bloque_seleccionado]
    
    for var1, var2, titulo_grafico in cruces_del_bloque:
        analizar_cruce(df, var1, var2, titulo_grafico)
        
    st.success("✅ Has llegado al final de este bloque temático. Puedes seleccionar otro en el menú superior.")