from flask import Flask, render_template, request
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
import json

app = Flask(__name__)
def collecter_failles(mot_cle="", limite=100):
    try:
        url = "https://services.nvd.nist.gov/rest/json/cves/2.0"
        
        params = {
            "resultsPerPage": limite,
        }
        
        if mot_cle:
            params["keywordSearch"] = mot_cle

        headers = {
            "Accept": "application/json"
        }

        response = requests.get(url, params=params, headers=headers, timeout=60)
        
        print(f"Status code: {response.status_code}")
        
        data = response.json()
        
        print(f"Total failles trouvées: {data.get('totalResults', 0)}")

        failles = []
        for item in data.get("vulnerabilities", []):
            cve = item.get("cve", {})

            score = 0
            metrics = cve.get("metrics", {})
            if "cvssMetricV31" in metrics:
                score = metrics["cvssMetricV31"][0]["cvssData"]["baseScore"]
            elif "cvssMetricV40" in metrics:
                score = metrics["cvssMetricV40"][0]["cvssData"]["baseScore"]
            elif "cvssMetricV2" in metrics:
                score = metrics["cvssMetricV2"][0]["cvssData"]["baseScore"]

            if score >= 7:
                niveau = "Critique"
            elif score >= 4:
                niveau = "Moderee"
            else:
                niveau = "Faible"

            descriptions = cve.get("descriptions", [])
            description = ""
            for d in descriptions:
                if d.get("lang") == "en":
                    description = d.get("value", "")
                    break

            failles.append({
                "id": cve.get("id", ""),
                "description": description[:200],
                "score": score,
                "niveau": niveau,
                "date": cve.get("published", "")[:10]
            })

        # Trier par date la plus récente
        failles.sort(key=lambda x: x["date"], reverse=True)
        
        return failles
    except Exception as e:
        print(f"Erreur: {e}")
        return []


# Page d'accueil
@app.route("/")
def accueil():
    failles = collecter_failles("", 100)
    critiques = len([f for f in failles if f["niveau"] == "Critique"])
    moderees = len([f for f in failles if f["niveau"] == "Moderee"])
    faibles = len([f for f in failles if f["niveau"] == "Faible"])
    return render_template("index.html",
        failles=failles,
        critiques=critiques,
        moderees=moderees,
        faibles=faibles
    )

# Page de recherche
@app.route("/recherche")
def recherche():
    q = request.args.get("q", "")
    failles = collecter_failles(q, 100)
    critiques = len([f for f in failles if f["niveau"] == "Critique"])
    moderees = len([f for f in failles if f["niveau"] == "Moderee"])
    faibles = len([f for f in failles if f["niveau"] == "Faible"])
    return render_template("resultats.html",
        failles=failles,
        query=q,
        critiques=critiques,
        moderees=moderees,
        faibles=faibles
    )
@app.route("/analyse")
def analyse():
    failles = collecter_failles("", 100)

    if not failles:
        return render_template("analyse.html",
            graphique1="", graphique2="",
            graphique3="", graphique4="",
            graphique5="", total=0)

    df = pd.DataFrame(failles)
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["semaine"] = df["date"].dt.isocalendar().week.astype(float)
    df["mois"] = df["date"].dt.month.astype(float)

    # 1. REGRESSION LINEAIRE SIMPLE
    # X = semaine, Y = nombre de failles
    from sklearn.linear_model import LinearRegression
    import numpy as np

    df_date = df.groupby("semaine").size().reset_index(name="count")
    df_date = df_date.dropna()

    X1 = df_date["semaine"].values.reshape(-1, 1)
    Y1 = df_date["count"].values

    reg1 = LinearRegression()
    reg1.fit(X1, Y1)
    Y1_pred = reg1.predict(X1)

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=df_date["semaine"], y=Y1,
        mode="markers", name="Réel",
        marker=dict(color="#00bfff", size=8)
    ))
    fig1.add_trace(go.Scatter(
        x=df_date["semaine"], y=Y1_pred,
        mode="lines", name="Régression",
        line=dict(color="#00ff41", width=2)
    ))
    fig1.update_layout(
        title="1. Régression Linéaire Simple — Failles par semaine",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font_color="#c9d1d9",
        legend=dict(bgcolor="#161b22")
    )
    graphique1 = fig1.to_html(full_html=False)

    # 2. REGRESSION LINEAIRE MULTIPLE
    # X = semaine + mois, Y = score moyen
    df_multi = df.groupby(["semaine", "mois"]).agg(
        score_moyen=("score", "mean")
    ).reset_index().dropna()

    X2 = df_multi[["semaine", "mois"]].values
    Y2 = df_multi["score_moyen"].values

    reg2 = LinearRegression()
    reg2.fit(X2, Y2)
    Y2_pred = reg2.predict(X2)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=list(range(len(Y2))), y=Y2,
        mode="markers", name="Score réel",
        marker=dict(color="#ffaa00", size=8)
    ))
    fig2.add_trace(go.Scatter(
        x=list(range(len(Y2_pred))), y=Y2_pred,
        mode="lines", name="Prédiction",
        line=dict(color="#00ff41", width=2)
    ))
    fig2.update_layout(
        title="2. Régression Linéaire Multiple — Score prédit (semaine + mois)",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font_color="#c9d1d9",
        legend=dict(bgcolor="#161b22")
    )
    graphique2 = fig2.to_html(full_html=False)

    # 3. REDUCTION DE DIMENSIONNALITE (PCA)
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA

    df_pca = df[["score", "semaine", "mois"]].dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_pca)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=X_pca[:, 0], y=X_pca[:, 1],
        mode="markers",
        marker=dict(
            color=df_pca["score"],
            colorscale="RdYlGn",
            size=6,
            showscale=True,
            colorbar=dict(title="Score")
        ),
        text=df["id"][:len(X_pca)],
        name="Failles"
    ))
    fig3.update_layout(
        title=f"3. Réduction Dimensionnalité (PCA) — Variance expliquée: {round(sum(pca.explained_variance_ratio_)*100, 1)}%",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font_color="#c9d1d9"
    )
    graphique3 = fig3.to_html(full_html=False)

    # 4. CLASSIFICATION SUPERVISEE
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    df_clf = df[["score", "semaine", "mois", "niveau"]].dropna()
    X4 = df_clf[["score", "semaine", "mois"]].values
    Y4 = df_clf["niveau"].values

    if len(set(Y4)) > 1 and len(X4) > 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X4, Y4, test_size=0.3, random_state=42
        )
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        accuracy = round(accuracy_score(y_test, y_pred) * 100, 1)

        niveaux = df_clf["niveau"].value_counts()
        colors = {"Critique": "#ff4444", "Moderee": "#ffaa00", "Faible": "#00ff41"}
        fig4 = go.Figure(data=[go.Pie(
            labels=niveaux.index,
            values=niveaux.values,
            marker=dict(colors=[colors.get(n, "#888") for n in niveaux.index]),
            hole=0.4
        )])
        fig4.update_layout(
            title=f"4. Classification Supervisée (Random Forest) — Précision: {accuracy}%",
            paper_bgcolor="#0d1117",
            font_color="#c9d1d9",
            legend=dict(bgcolor="#161b22")
        )
    else:
        fig4 = go.Figure()
        fig4.update_layout(title="4. Classification Supervisée — Données insuffisantes")

    graphique4 = fig4.to_html(full_html=False)

    # 5. CLASSIFICATION NON SUPERVISEE (K-Means)
    from sklearn.cluster import KMeans

    df_kmeans = df[["score", "semaine"]].dropna()
    X5 = df_kmeans.values

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X5)

    cluster_names = {0: "Groupe A", 1: "Groupe B", 2: "Groupe C"}
    colors5 = ["#00ff41", "#00bfff", "#ff4444"]

    fig5 = go.Figure()
    for i in range(3):
        mask = clusters == i
        fig5.add_trace(go.Scatter(
            x=X5[mask, 1],
            y=X5[mask, 0],
            mode="markers",
            name=cluster_names[i],
            marker=dict(color=colors5[i], size=7, opacity=0.8)
        ))
    fig5.update_layout(
        title="5. Classification Non Supervisée (K-Means) — 3 groupes de failles",
        xaxis_title="Semaine",
        yaxis_title="Score",
        paper_bgcolor="#0d1117",
        plot_bgcolor="#0d1117",
        font_color="#c9d1d9",
        legend=dict(bgcolor="#161b22")
    )
    graphique5 = fig5.to_html(full_html=False)

    return render_template("analyse.html",
        graphique1=graphique1,
        graphique2=graphique2,
        graphique3=graphique3,
        graphique4=graphique4,
        graphique5=graphique5,
        total=len(failles)
    )
@app.route("/faille/<cve_id>")
def detail_faille(cve_id):
    try:
        url = f"https://services.nvd.nist.gov/rest/json/cves/2.0"
        params = {"cveId": cve_id}
        headers = {"Accept": "application/json"}
        response = requests.get(url, params=params, headers=headers, timeout=30)
        data = response.json()

        vulnerabilities = data.get("vulnerabilities", [])
        if not vulnerabilities:
            return "Faille non trouvée", 404

        cve = vulnerabilities[0].get("cve", {})

        # Score
        score = 0
        severite = "N/A"
        vecteur = "N/A"
        metrics = cve.get("metrics", {})
        if "cvssMetricV31" in metrics:
            cvss = metrics["cvssMetricV31"][0]["cvssData"]
            score = cvss.get("baseScore", 0)
            severite = cvss.get("baseSeverity", "N/A")
            vecteur = cvss.get("vectorString", "N/A")
        elif "cvssMetricV2" in metrics:
            cvss = metrics["cvssMetricV2"][0]["cvssData"]
            score = cvss.get("baseScore", 0)
            severite = metrics["cvssMetricV2"][0].get("baseSeverity", "N/A")
            vecteur = cvss.get("vectorString", "N/A")

        # Niveau
        if score >= 7:
            niveau = "Critique"
        elif score >= 4:
            niveau = "Moderee"
        else:
            niveau = "Faible"

        # Description complète
        descriptions = cve.get("descriptions", [])
        description = ""
        for d in descriptions:
            if d.get("lang") == "en":
                description = d.get("value", "")
                break

        # Références
        references = []
        for ref in cve.get("references", [])[:5]:
            references.append({
                "url": ref.get("url", ""),
                "source": ref.get("source", "")
            })

        # Faiblesses
        faiblesses = []
        for weakness in cve.get("weaknesses", []):
            for desc in weakness.get("description", []):
                if desc.get("lang") == "en":
                    faiblesses.append(desc.get("value", ""))

        faille = {
            "id": cve.get("id", ""),
            "description": description,
            "score": score,
            "niveau": niveau,
            "severite": severite,
            "vecteur": vecteur,
            "date": cve.get("published", "")[:10],
            "modifie": cve.get("lastModified", "")[:10],
            "references": references,
            "faiblesses": faiblesses
        }

        return render_template("detail.html", faille=faille)

    except Exception as e:
        print(f"Erreur: {e}")
        return "Erreur lors de la récupération", 500
if __name__ == "__main__":
    app.run(debug=True)
