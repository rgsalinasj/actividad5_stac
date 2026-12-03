"""
Actividad 5: Chatbot de consulta en lenguaje natural
Sistema de Gestión del Conocimiento - CloudSync Engineering
Autor: Rafael Salinas
"""

import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ==============================================================================
# 1. BASE DE CONOCIMIENTOS
# ==============================================================================
BASE_CONOCIMIENTOS = [
    {
        "id": "DOC-001",
        "titulo": "Manual de Arquitectura Cloud y Despliegue en AWS",
        "categoria": "Infraestructura",
        "contenido": (
            "Este documento describe la arquitectura de microservicios de CloudSync Engineering "
            "desplegada sobre Amazon Web Services (AWS). Incluye estándares para buckets S3 "
            "cifrados mediante Terraform, políticas de control de acceso IAM, balanceo de carga "
            "y contenedores Docker orquestados en ECS."
        ),
        "relacionados": ["DOC-002", "DOC-004"]
    },
    {
        "id": "DOC-002",
        "titulo": "Guía de Seguridad DevSecOps y Escaneo de Vulnerabilidades",
        "categoria": "Seguridad",
        "contenido": (
            "Establece los protocolos obligatorios de auditoría continua en pipelines CI/CD. "
            "Detalla el uso de Trivy para escaneo de imágenes de contenedores Docker y OWASP ZAP "
            "para pruebas dinámicas de seguridad en APIs REST antes de pasar a producción."
        ),
        "relacionados": ["DOC-001", "DOC-003"]
    },
    {
        "id": "DOC-003",
        "titulo": "Política de Control de Versiones y Revisión de Código",
        "categoria": "Desarrollo",
        "contenido": (
            "Define el flujo de trabajo basado en GitFlow para todos los repositorios corporativos. "
            "Todo Pull Request hacia la rama main requiere al menos dos aprobaciones de revisores "
            "técnicos, pruebas unitarias automatizadas con cobertura mínima del 85% y validación de linter."
        ),
        "relacionados": ["DOC-002"]
    },
    {
        "id": "DOC-004",
        "titulo": "Protocolo de Respuesta ante Incidentes y Alta Disponibilidad",
        "categoria": "Operaciones",
        "contenido": (
            "Procedimiento operativo estándar para gestionar caídas de servicio o degradación de "
            "latencia. Define los tiempos máximos de respuesta (SLA de 15 minutos para incidentes críticos), "
            "escalamiento a ingenieros de guardia y redacción de informes Post-Mortem."
        ),
        "relacionados": ["DOC-001"]
    }
]

# ==============================================================================
# 2. PROCESAMIENTO Y RECUPERACIÓN DE INFORMACIÓN
# ==============================================================================
def inicializar_motor_busqueda(documentos):
    corpus = [
        f"{doc['titulo']} {doc['categoria']} {doc['contenido']}" 
        for doc in documentos
    ]
    vectorizador = TfidfVectorizer(stop_words=None)
    matriz_tfidf = vectorizador.fit_transform(corpus)
    return vectorizador, matriz_tfidf


def procesar_consulta(consulta_usuario, vectorizador, matriz_tfidf, documentos):
    consulta_limpia = consulta_usuario.strip().lower()
    vector_consulta = vectorizador.transform([consulta_limpia])
    similitudes = cosine_similarity(vector_consulta, matriz_tfidf).flatten()
    
    indice_mejor = int(np.argmax(similitudes))
    puntaje_maximo = float(similitudes[indice_mejor])
    
    return indice_mejor, puntaje_maximo, similitudes


# ==============================================================================
# 3. GENERACIÓN DE RESPUESTA
# ==============================================================================
def generar_respuesta(consulta_usuario, indice_mejor, puntaje_maximo, similitudes, documentos):
    umbral_relevancia = 0.08
    consulta_lower = consulta_usuario.lower()

    if puntaje_maximo < umbral_relevancia:
        return (
            "No encontré documentos que coincidan directamente con tu consulta en la base de "
            "conocimientos actual. Puedes preguntarme sobre **arquitectura AWS**, **seguridad DevSecOps**, "
            "**control de versiones GitFlow** o **respuesta ante incidentes**."
        )

    doc_principal = documentos[indice_mejor]

    palabras_relacion = ["relacionado", "relacionados", "recomienda", "recomendación", "similares", "otros documentos"]
    if any(palabra in consulta_lower for palabra in palabras_relacion):
        ids_rel = doc_principal["relacionados"]
        docs_rel = [d for d in documentos if d["id"] in ids_rel]
        
        lista_rel = "\n".join(
            [f"- **{d['id']} — {d['titulo']}** *(Categoría: {d['categoria']})*" for d in docs_rel]
        )
        return (
            f"Con base en el tema principal identificado (**{doc_principal['titulo']}**), "
            f"te recomiendo revisar los siguientes documentos relacionados:\n\n{lista_rel}"
        )

    palabras_general = ["de qué trata", "resumen", "explica", "qué contiene", "información general"]
    if any(palabra in consulta_lower for palabra in palabras_general):
        return (
            f"### {doc_principal['titulo']} (`{doc_principal['id']}`)\n"
            f"**Categoría:** {doc_principal['categoria']} | **Relevancia:** {puntaje_maximo:.2f}\n\n"
            f"**Resumen del contenido:** {doc_principal['contenido']}"
        )

    return (
        f"Según el documento **{doc_principal['titulo']}** (`{doc_principal['id']}`), "
        f"la información aplicable a tu consulta es la siguiente:\n\n"
        f"> {doc_principal['contenido']}\n\n"
        f"*Índice de coincidencia semántica: {puntaje_maximo:.2f}*"
    )


# ==============================================================================
# 4. INTERFAZ DE USUARIO Y VALIDACIÓN DE ENTRADAS
# ==============================================================================
def main():
    st.set_page_config(page_title="Asistente CloudSync Engineering", page_icon="🤖", layout="centered")
    st.title("🤖 Asistente de Consulta Documental")
    st.caption("CloudSync Engineering — Sistema de Consulta en Lenguaje Natural (Enfoque RAG)")

    try:
        vectorizador, matriz_tfidf = inicializar_motor_busqueda(BASE_CONOCIMIENTOS)
    except Exception as error:
        st.error(f"Error crítico al inicializar la base de conocimientos: {error}")
        return

    with st.sidebar:
        st.header("📚 Base de Conocimientos")
        for doc in BASE_CONOCIMIENTOS:
            st.markdown(f"**{doc['id']}**: {doc['titulo']} *({doc['categoria']})*")

    if "mensajes" not in st.session_state:
        st.session_state.mensajes = [
            {
                "role": "assistant",
                "content": (
                    "Hola. Soy el asistente técnico de **CloudSync Engineering**. "
                    "Puedes preguntarme de qué trata un documento, pedir recomendaciones de lectura "
                    "o hacer consultas técnicas en lenguaje natural."
                )
            }
        ]

    for msg in st.session_state.mensajes:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    entrada_usuario = st.chat_input("Escribe tu consulta sobre los documentos técnicos...")

    if entrada_usuario is not None:
        if not entrada_usuario.strip():
            st.warning("⚠️ Por favor, ingresa una consulta válida antes de enviar.")
            return

        st.session_state.mensajes.append({"role": "user", "content": entrada_usuario})
        with st.chat_message("user"):
            st.markdown(entrada_usuario)

        try:
            idx, puntaje, sims = procesar_consulta(
                entrada_usuario, vectorizador, matriz_tfidf, BASE_CONOCIMIENTOS
            )
            respuesta = generar_respuesta(
                entrada_usuario, idx, puntaje, sims, BASE_CONOCIMIENTOS
            )
        except Exception as e:
            respuesta = f"❌ Ocurrió un error al procesar tu solicitud: {str(e)}"

        st.session_state.mensajes.append({"role": "assistant", "content": respuesta})
        with st.chat_message("assistant"):
            st.markdown(respuesta)


if __name__ == "__main__":
    main()
