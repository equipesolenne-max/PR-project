# E00–E01 | Pourquoi 93,08 % d'AUROC et 24,33 % de rappel ?

Le classement et la décision répondent à deux questions. L'AUROC compte les paires bien ordonnées. Le rappel au seuil compte les défauts dont le score dépasse la limite issue des normales. Dans les prédictions C5 archivées, 72, 83 et 72 défauts sur 100 restent sous cette limite, avant toute abstention.

## Chaîne vérifiée

Lecture du moteur, du pilote, de study.py, des profils, de la démo et des sorties v4. verify_delivery.py de v4 a confirmé les empreintes, partitions et matrices. Le train normal officiel de candle fournit les 39 premières images de calibration fixes puis des préfixes de permutations NumPy (42, 73, 101) du reste pour les références. Les tests sont disjoints mais déjà examinés. Les graines partagent la calibration et les tests. Le pilote synthetic bottle a sélectionné 448 px. ResNet18 et DINOv2 sont normalisés par famille puis ensemble. Une banque C5 contient 5 × 1024 patchs. La distance est 1 moins le cosinus maximal, sans contrainte de position. La moyenne des 20 plus grandes distances sur 1024 dilue potentiellement un défaut isolé.

Le seuil strictement dépassé est la 38e valeur ordonnée sur 39. C'est exactement la décision conforme à 5 %, égalités incluses de façon conservatrice. La résolution est 1/40. Le quantile pixel 99,5 % est estimé sur les cartes de calibration avant interpolation, sans garantie par image. La distance globale minimale entre descripteurs moyens normalisés utilise le maximum de calibration comme limite. La bande de ±5 % du seuil image et le rejet de domaine n'interviennent pas dans le rappel brut.

## Reconstruction sans retirer de normales

audit_scores.py reproduit les trois seuils à 1e-5 près. Les mêmes normales 0836, 0965 et 0393 dépassent Q3 + 1,5 IQR pour les trois graines. Elles déterminent ensemble la queue du classement. Le second maximum vaut 0,19042, 0,21191 et 0,19769 contre des médianes défectueuses de 0,1770, 0,1780 et 0,1802. Ce ne sont pas des preuves d'erreurs d'annotation. Aucun retrait. Les médianes des normales de calibration (0,1242 à 0,1307) sont proches du test normal (0,1244 à 0,1288). Tests KS descriptifs p=0,393, 0,620 et 0,505. Une différence de queue reste plausible. Les références sont évaluées par retrait unitaire pour éviter l'auto-appariement, avec quatre voisins images disponibles, donc sans équivalence exacte avec C5.

## Décomposition rétrospective

À score identique, passer de 5 à 10 % de niveau conforme donne 65,33 % de rappel à 5,00 % de FPR empirique. Le déplacement du seuil explique donc une part importante du déficit. Même en lisant la courbe ROC du test après coup, le meilleur rappel observable sous 5 % de FPR n'atteint que 68, 69 et 65 %. Sous 10 % il atteint 82, 84 et 83 %. Ces bornes descriptives ne sont pas des seuils utilisables. L'intersection des distributions limite la représentation. Le rappel v4 des défauts de surface au plus 0,1 % est 14,41 %. Une autre agrégation mérite donc un essai.

Voir diagnostic.csv, normals.csv, retrospective.csv, run.log et les figures diagnostic.png et calibration.png. Le jeu candle reste exploratoire. Les 39 normales apporteraient environ quatre excès au-dessus du 90e centile, insuffisants pour une estimation crédible de queue EVT. Méthode écartée.
