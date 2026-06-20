# Rapport de Projet de Fin d'Études

## Détection des Lignes de Démarcation
### Système de Vision par Ordinateur pour Véhicules Autonomes

*Python · OpenCV · NumPy · Transformée de Hough*

---

**[INSÉRER IMAGE DE COUVERTURE ICI]**

---

## Informations sur l'étudiant

| | |
|---|---|
| **Étudiant** | Yassine NABIL |
| **Filière** | Licence — Intelligence Artificielle & Big Data |
| **Email** | yassinenabil34@gmail.com |
| **GitHub** | github.com/yass-nab |
| **Établissement** | ENSA Khouribga — Université Sultan Moulay Slimane |
| **Site web** | http://ensak.usms.ac.ma/ensak/ |
| **Année académique** | 2025 — 2026 |

*École Nationale des Sciences Appliquées de Khouribga — Université Sultan Moulay Slimane*

---

## Résumé

Ce rapport présente le travail réalisé dans le cadre du Projet de Fin d'Études (PFE) de la licence en Intelligence Artificielle et Big Data à l'École Nationale des Sciences Appliquées de Khouribga (ENSA Khouribga), rattachée à l'Université Sultan Moulay Slimane.

Le projet porte sur la conception d'un système de détection automatique des lignes de démarcation routières destiné aux véhicules autonomes. La solution s'appuie sur un pipeline de vision par ordinateur implémenté en Python avec OpenCV, comprenant : conversion en niveaux de gris, filtrage gaussien, détection de contours par l'algorithme de Canny, masquage de la région d'intérêt (ROI), détection de lignes par la Transformée de Hough, et lissage temporel.

Le système a été testé sur une vidéo de conduite réelle de 65 secondes (832x464 pixels, 60 images/seconde, 3 925 images). Il produit une vidéo de sortie avec les lignes de voie en vert et une alerte de sortie de voie en rouge.

**Mots-clés :** Détection de voies, Vision par ordinateur, OpenCV, Transformée de Hough, Véhicules autonomes.

---

## Table des matières

1. Introduction
2. Contexte et Problématique
   - 2.1 Contexte du projet
   - 2.2 Défis techniques
3. État de l'Art
   - 3.1 Approches par vision par ordinateur classique
   - 3.2 Approches par apprentissage profond
   - 3.3 Choix retenu
4. Architecture du Système
5. Pipeline de Traitement
   - 5.1 Acquisition de la vidéo
   - 5.2 Conversion en niveaux de gris
   - 5.3 Filtrage gaussien
   - 5.4 Détection de contours (Canny)
   - 5.5 Région d'intérêt (ROI)
   - 5.6 Transformée de Hough
   - 5.7 Lissage temporel
   - 5.8 Alerte de sortie de voie
6. Implémentation et Environnement
7. Résultats et Analyse
8. Limites et Perspectives d'Amélioration
9. Conclusion
10. Références Bibliographiques

---

## 1. Introduction

La sécurité routière constitue l'un des enjeux majeurs du secteur automobile. Chaque année, des millions d'accidents sont causés par des erreurs humaines, dont une part importante est liée à des sorties involontaires de voie. Le développement des véhicules autonomes et des systèmes d'aide à la conduite (ADAS) représente une réponse technologique à cette problématique.

Au cœur de ces systèmes, la détection des lignes de démarcation est une fonction essentielle. Elle permet au véhicule de localiser sa position sur la route, d'anticiper les virages et de générer des alertes en cas de déviation.

Ce projet propose une implémentation complète d'un système de détection de voies basé sur la vision par ordinateur, en utilisant Python et la bibliothèque OpenCV. L'approche choisie repose sur des algorithmes éprouvés — la détection de Canny et la Transformée de Hough — permettant d'obtenir des résultats fiables sans nécessiter de données d'entraînement.

---

## 2. Contexte et Problématique

### 2.1 Contexte du projet

Ce projet s'inscrit dans le module de projets *Analyse de Données & Machine Learning* de l'ENSA Khouribga (projet 4.23) :

> « Créer un système capable de se connecter à des véhicules autonomes et à des robots suiveurs de lignes pour les aider à détecter en temps réel les lignes de démarcation sur une route. »

### 2.2 Défis techniques

- **Variabilité de l'éclairage :** ombre, contre-jour, nuit ou pluie affectent la visibilité des marquages.
- **Qualité variable des marquages :** lignes effacées ou recouvertes selon le type de route.
- **Bruit dans l'image :** textures de la route, véhicules, et objets en bordure de voie.
- **Nécessité de traitement en temps réel** pour un usage embarqué.
- **Stabilité temporelle :** les lignes ne doivent pas osciller d'une image à l'autre.

---

## 3. État de l'Art

### 3.1 Approches par vision par ordinateur classique

- **Transformée de Hough :** technique mathématique de détection de droites dans une image de contours. Approche retenue pour sa légèreté et son interprétabilité.
- **Seuillage de couleur (HSV) :** isolation des pixels blancs et jaunes des marquages routiers.
- **Filtres de gradient (Sobel) :** détection des transitions d'intensité, précurseurs de l'algorithme de Canny.

### 3.2 Approches par apprentissage profond

Plusieurs architectures de réseaux de neurones ont été proposées pour la détection de voies :

- **LaneNet (2018) :** réseau de segmentation et détection d'instances de voies. Nécessite des milliers d'images annotées.
- **SCNN — Spatial CNN (2018) :** propagation spatiale entre lignes et colonnes, robuste à l'occlusion partielle.
- **Ultra Fast Lane Detection (2020) :** détection très rapide (300+ images/seconde sur GPU).

### 3.3 Choix retenu

| Critère | Vision classique (retenu) | Deep Learning |
|---|---|---|
| Données requises | Aucune | Milliers d'images annotées |
| Ressources calcul | CPU standard | GPU recommandé |
| Interprétabilité | Totale | Boîte noire |
| Temps de développement | Quelques heures | Plusieurs semaines |

---

## 4. Architecture du Système

Le système développé est composé d'un pipeline séquentiel de huit étapes, appliquées à chaque image de la vidéo d'entrée.

**[FIGURE 2 — PIPELINE COMPLET DU SYSTÈME DE DÉTECTION DE LIGNES DE VOIE]**
**[INSÉRER IMAGE ICI]**

| Étape | Module | Fonction principale |
|---|---|---|
| 1 | Lecture vidéo | Ouverture et lecture de la vidéo image par image |
| 2 | Niveaux de gris | Conversion en une seule composante d'intensité |
| 3 | Flou gaussien | Réduction du bruit avant détection de contours |
| 4 | Canny edges | Détection des contours dans l'image |
| 5 | Masque ROI | Limitation de l'analyse à la zone de la route |
| 6 | Hough probabiliste | Détection des segments de droites (lignes de voie) |
| 7 | Lissage temporel | Stabilisation des lignes entre images successives |
| 8 | Alerte + rendu | Détection de déviation et écriture de la vidéo finale |

---

## 5. Pipeline de Traitement

### 5.1 Acquisition de la vidéo

| Paramètre | Valeur |
|---|---|
| Fichier source | vehicle.mp4 |
| Résolution | 832 x 464 pixels |
| Fréquence d'images | 60 images par seconde |
| Nombre total d'images | 3 925 |
| Durée | ~65 secondes |

### 5.2 Conversion en niveaux de gris

Chaque image couleur est convertie en image en niveaux de gris. Cette étape réduit la quantité d'information à traiter et simplifie les opérations suivantes, sans perdre l'information de contour nécessaire à la détection des lignes.

### 5.3 Filtrage gaussien

Un filtre gaussien de noyau 5x5 est appliqué pour réduire le bruit présent dans l'image. Cette étape est indispensable avant la détection de contours, car elle évite que de petites variations de luminosité soient interprétées comme des contours.

### 5.4 Détection de contours par l'algorithme de Canny

L'algorithme de Canny détecte les contours en plusieurs étapes : calcul du gradient d'intensité, affinement des contours, puis seuillage pour ne conserver que les contours significatifs. Deux seuils sont utilisés (50 et 150) : un contour est validé s'il dépasse le seuil haut, ou s'il est connecté à un contour valide et dépasse le seuil bas.

**[FIGURE 3 — ÉTAPES DE L'ALGORITHME DE CANNY APPLIQUÉES À UNE IMAGE DE LA VIDÉO]**
**[INSÉRER IMAGE ICI]**

### 5.5 Masquage de la région d'intérêt (ROI)

Pour concentrer l'analyse sur la route devant le véhicule, un masque en forme de trapèze est appliqué. Tout ce qui se trouve hors de cette zone (ciel, végétation, bâtiments) est ignoré. Ce masque a été calibré spécifiquement pour la résolution 832x464 de la vidéo utilisée.

### 5.6 Transformée de Hough

La Transformée de Hough est une méthode mathématique permettant de détecter des droites dans une image de contours. Chaque segment détecté est ensuite classé comme appartenant à la ligne de voie gauche ou droite selon son inclinaison, puis les segments d'un même côté sont moyennés pour obtenir une ligne unique et représentative.

| Paramètre | Valeur | Rôle |
|---|---|---|
| Seuil de détection | 40 | Nombre minimum de votes pour valider une droite |
| Longueur minimale | 20 px | Longueur minimale d'un segment accepté |
| Écart maximal | 200 px | Distance maximale entre deux segments fusionnés |

### 5.7 Lissage temporel

Pour éviter que les lignes détectées n'oscillent ou ne sautent d'une image à l'autre, un système de mémoire est mis en place : les 10 dernières lignes détectées sont conservées, et la ligne affichée est la moyenne de ces dernières mesures. Ce mécanisme produit un résultat visuel fluide et stable, même lorsque la détection est ponctuellement imparfaite sur une image.

**[FIGURE 4 — PRINCIPE DU LISSAGE TEMPOREL : MOYENNE DES 10 DERNIÈRES DÉTECTIONS]**
**[INSÉRER IMAGE ICI]**

### 5.8 Alerte de sortie de voie

Le centre de la voie est estimé à partir de la position des deux lignes détectées. Si ce centre s'éloigne trop du centre de l'image (plus de 60 pixels d'écart), le système considère que le véhicule dévie de sa voie : la zone de circulation passe alors au rouge et un message d'avertissement s'affiche. En conditions normales, la zone reste verte avec l'indication « Lane: OK ».

**[FIGURE 5 — DÉTECTION NORMALE (ZONE VERTE) ET ALERTE DE SORTIE DE VOIE (ZONE ROUGE)]**
**[INSÉRER IMAGE ICI]**

---

## 6. Implémentation et Environnement de Développement

| Composant | Détail |
|---|---|
| Étudiant | Yassine NABIL |
| Établissement | ENSA Khouribga — Université Sultan Moulay Slimane |
| Filière | Licence Intelligence Artificielle & Big Data |
| Année académique | 2025 — 2026 |
| Système d'exploitation | Windows 11 |
| IDE | Visual Studio Code |
| Langage | Python 3.13.6 |
| Bibliothèque principale | OpenCV (opencv-python) 4.13.0 |
| Bibliothèques annexes | NumPy, Matplotlib, collections |
| Environnement virtuel | venv (Python standard) |

### 6.1 Structure du projet

*(Section à compléter — l'arborescence du projet n'était pas lisible dans le document source.)*

---

## 7. Résultats et Analyse

### 7.1 Résultats quantitatifs

| Métrique | Valeur |
|---|---|
| Nombre total d'images traitées | 3 925 |
| Résolution vidéo d'entrée | 832 x 464 pixels |
| Fréquence d'images | 60 images par seconde |
| Fenêtre de lissage temporel | 10 images consécutives |
| Seuil d'alerte de déviation | 60 pixels du centre |
| Format de sortie | MP4 |

### 7.2 Analyse qualitative

- Détection correcte des lignes de voie dans les conditions normales de conduite.
- Lissage efficace : les lignes détectées restent stables d'une image à l'autre.
- Zone verte entre les lignes : visualisation claire de la voie de circulation.
- Alerte de sortie de voie fonctionnelle et déclenchée correctement lors des déviations.

### 7.3 Comportement selon les conditions

| Situation | Comportement observé |
|---|---|
| Éclairage normal | Détection très fiable |
| Zones d'ombre | Détection parfois instable |
| Routes sans marquage | Aucune ligne détectée |
| Virages prononcés | Détection moins précise (approximation par droites) |

---

## 8. Limites et Perspectives d'Amélioration

### 8.1 Limites actuelles

- Le système détecte uniquement des lignes droites. Les virages serrés sont mal modélisés.
- Les conditions d'éclairage extrêmes (forte luminosité ou obscurité) réduisent la qualité de la détection.
- Le masque ROI est calibré manuellement et ne s'adapte pas automatiquement à d'autres résolutions.
- Le système ne distingue pas les lignes blanches des lignes jaunes.

### 8.2 Améliorations proposées

- Seuillage adaptatif des couleurs (espace HSV) pour mieux isoler les marquages blancs et jaunes.
- Modélisation des virages par des courbes polynomiales plutôt que par des droites.
- Calibration automatique de la zone d'intérêt en fonction de la caméra et de l'angle de montage.
- Intégration de l'apprentissage profond (réseau de neurones léger) pour les scénarios complexes.
- Adaptation du système pour fonctionner avec une caméra en direct.

---

## 9. Conclusion

Ce projet de fin d'études a permis de concevoir et de mettre en œuvre un système complet de détection des lignes de démarcation sur des vidéos de conduite réelle. En s'appuyant sur un pipeline de vision par ordinateur classique —

> **Note :** le texte de cette section est coupé dans le PDF source (la dernière phrase s'arrête après « pipeline de vision par ordinateur classique — »). Tu devras compléter la conclusion toi-même ou me renvoyer la version intégrale du texte source si tu l'as ailleurs.

---

## 10. Références Bibliographiques

> **Note :** cette section apparaît vide/corrompue dans l'extraction du PDF source (le texte récupéré n'était qu'un fragment illisible). Il faudra réinsérer la liste complète des références.

---

*Détection des Lignes de Démarcation — Rapport PFE ENSA Khouribga — 2025/2026*
