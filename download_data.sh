#!/bin/sh
# Download the DepMap 24Q4 and STRING v12.0 files used by the project into data/.
set -e
mkdir -p data
F=https://ndownloader.figshare.com/files
curl -fL -o data/Model.csv      $F/51065297
curl -fL -o data/Expr.csv       $F/51065489   # OmicsExpressionProteinCodingGenesTPMLogp1.csv
curl -fL -o data/GeneEffect.csv $F/51064667   # CRISPRGeneEffect.csv
curl -fL -o data/CNGene.csv     $F/51065324   # OmicsCNGene.csv
curl -fL -o data/Damaging.csv   $F/51065747   # OmicsSomaticMutationsMatrixDamaging.csv
curl -fL -o data/Hotspot.csv    $F/51065750   # OmicsSomaticMutationsMatrixHotspot.csv
curl -fL -o data/Gene.csv       $F/51065183
curl -fL -o data/string_physical.txt.gz https://stringdb-downloads.org/download/protein.physical.links.v12.0/9606.protein.physical.links.v12.0.txt.gz
curl -fL -o data/string_info.txt.gz     https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz
