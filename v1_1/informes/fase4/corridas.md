# Fase 4: las corridas una por una

Generado por `scripts/fase4_detalle.py` (datos en `detalle.json`). Una fila por corrida de ajuste fino: las 64 de la fase 4 (transformer v1 y v1.1, GRU y transformer sin pre-entrenar con huecos) y sus 43 pares de v0. «Mejor época» es la de mejor métrica de validación: es el modelo que se guarda y con el que se predice. «Val» y «Test» son la métrica principal de la tarea calculada sobre las predicciones guardadas. «Minutos» es el tiempo de entrenamiento que informa el script; las corridas de v0 no lo tienen porque sus registros de Slurm no están en esta carpeta.

## T1 (AUL)

| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |
|---|---|---|---|---|---|---|---|
| Transformer v0 | `v0/runs/t1_l2v_lr0001` | 19 | 14 | 0,609 | 0,613 | 176 | — |
| Transformer v0 | `v0/runs/t1_l2v_lr0001_s1` | 19 | 19 | 0,613 | 0,622 | 173 | — |
| Transformer v0 | `v0/runs/t1_l2v_lr0001_s2` | 13 | 8 | 0,613 | 0,621 | 175 | — |
| Transformer v1 | `v1_1/runs/v1pre/t1_l2v_lr0001` | 17 | 12 | 0,619 | 0,626 | 167 | 28 |
| Transformer v1 | `v1_1/runs/v1pre/t1_l2v_lr0001_s1` | 15 | 10 | 0,622 | 0,629 | 165 | 26 |
| Transformer v1 | `v1_1/runs/v1pre/t1_l2v_lr0001_s2` | 18 | 15 | 0,623 | 0,630 | 166 | 30 |
| Transformer v1.1 | `v1_1/runs/t1_l2v_lr0001` | 10 | 5 | 0,612 | 0,614 | 167 | 17 |
| Transformer v1.1 | `v1_1/runs/t1_l2v_lr0001_s1` | 15 | 14 | 0,616 | 0,625 | 166 | 25 |
| Transformer v1.1 | `v1_1/runs/t1_l2v_lr0001_s2` | 18 | 13 | 0,617 | 0,624 | 167 | 30 |
| GRU v0 | `v0/runs/t1_gru_s0` | 16 | 11 | 0,611 | 0,614 | 123 | — |
| GRU v0 | `v0/runs/t1_gru_s1` | 16 | 11 | 0,607 | 0,614 | 121 | — |
| GRU v0 | `v0/runs/t1_gru_s2` | 26 | 26 | 0,611 | 0,619 | 122 | — |
| GRU con huecos | `v1_1/runs/t1_gru_s0` | 17 | 15 | 0,612 | 0,617 | 111 | 42 |
| GRU con huecos | `v1_1/runs/t1_gru_s1` | 17 | 12 | 0,613 | 0,617 | 114 | 41 |
| GRU con huecos | `v1_1/runs/t1_gru_s2` | 17 | 13 | 0,609 | 0,619 | 113 | 42 |
| Sin pre-entrenar v0 | `v0/runs/t1_scratch_s0` | 19 | 14 | 0,553 | 0,563 | 175 | — |
| Sin pre-entrenar con huecos | `v1_1/runs/t1_scratch_s0` | 12 | 7 | 0,572 | 0,580 | 167 | 21 |

## T2 (QWK)

| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |
|---|---|---|---|---|---|---|---|
| Transformer v0 | `v0/runs/t2_l2v_s0` | 14 | 14 | 0,828 | 0,830 | 164 | — |
| Transformer v0 | `v0/runs/t2_l2v_s1` | 13 | 13 | 0,827 | 0,829 | 168 | — |
| Transformer v0 | `v0/runs/t2_l2v_s2` | 26 | 25 | 0,831 | 0,830 | 167 | — |
| Transformer v1 | `v1_1/runs/v1pre/t2_l2v_s0` | 19 | 14 | 0,832 | 0,831 | 157 | 31 |
| Transformer v1 | `v1_1/runs/v1pre/t2_l2v_s1` | 17 | 17 | 0,831 | 0,831 | 158 | 28 |
| Transformer v1 | `v1_1/runs/v1pre/t2_l2v_s2` | 25 | 24 | 0,830 | 0,829 | 160 | 40 |
| Transformer v1.1 | `v1_1/runs/t2_l2v_s0` | 19 | 17 | 0,831 | 0,828 | 156 | 31 |
| Transformer v1.1 | `v1_1/runs/t2_l2v_s1` | 24 | 20 | 0,832 | 0,830 | 159 | 38 |
| Transformer v1.1 | `v1_1/runs/t2_l2v_s2` | 18 | 18 | 0,830 | 0,830 | 160 | 29 |
| GRU v0 | `v0/runs/t2_gru_s0` | 17 | 15 | 0,829 | 0,829 | 107 | — |
| GRU v0 | `v0/runs/t2_gru_s1` | 15 | 12 | 0,828 | 0,826 | 112 | — |
| GRU v0 | `v0/runs/t2_gru_s2` | 9 | 4 | 0,826 | 0,827 | 107 | — |
| GRU con huecos | `v1_1/runs/t2_gru_s0` | 17 | 14 | 0,829 | 0,828 | 102 | 42 |
| GRU con huecos | `v1_1/runs/t2_gru_s1` | 14 | 9 | 0,829 | 0,827 | 103 | 34 |
| GRU con huecos | `v1_1/runs/t2_gru_s2` | 9 | 4 | 0,823 | 0,823 | 104 | 22 |
| Sin pre-entrenar v0 | `v0/runs/t2_scratch_s0` | 35 | 31 | 0,739 | 0,745 | 166 | — |
| Sin pre-entrenar con huecos | `v1_1/runs/t2_scratch_s0` | 35 | 31 | 0,757 | 0,757 | 156 | 56 |

## T3 (AUL)

| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |
|---|---|---|---|---|---|---|---|
| Transformer v0 | `v0/runs/t3_l2v_s0` | 25 | 20 | 0,714 | 0,727 | 176 | — |
| Transformer v0 | `v0/runs/t3_l2v_s1` | 20 | 19 | 0,708 | 0,725 | 175 | — |
| Transformer v0 | `v0/runs/t3_l2v_s2` | 12 | 9 | 0,710 | 0,723 | 173 | — |
| Transformer v1 | `v1_1/runs/v1pre/t3_l2v_s0` | 15 | 10 | 0,714 | 0,732 | 166 | 24 |
| Transformer v1 | `v1_1/runs/v1pre/t3_l2v_s1` | 17 | 12 | 0,718 | 0,736 | 165 | 27 |
| Transformer v1 | `v1_1/runs/v1pre/t3_l2v_s2` | 14 | 9 | 0,715 | 0,729 | 166 | 22 |
| Transformer v1.1 | `v1_1/runs/t3_l2v_s0` | 15 | 11 | 0,710 | 0,727 | 166 | 24 |
| Transformer v1.1 | `v1_1/runs/t3_l2v_s1` | 14 | 9 | 0,712 | 0,729 | 166 | 22 |
| Transformer v1.1 | `v1_1/runs/t3_l2v_s2` | 14 | 9 | 0,710 | 0,724 | 165 | 22 |
| GRU v0 | `v0/runs/t3_gru_s0` | 12 | 7 | 0,689 | 0,702 | 120 | — |
| GRU v0 | `v0/runs/t3_gru_s1` | 12 | 7 | 0,683 | 0,701 | 121 | — |
| GRU v0 | `v0/runs/t3_gru_s2` | 12 | 7 | 0,689 | 0,703 | 118 | — |
| GRU con huecos | `v1_1/runs/t3_gru_s0` | 9 | 4 | 0,685 | 0,696 | 111 | 22 |
| GRU con huecos | `v1_1/runs/t3_gru_s1` | 19 | 14 | 0,686 | 0,703 | 108 | 45 |
| GRU con huecos | `v1_1/runs/t3_gru_s2` | 9 | 4 | 0,684 | 0,698 | 110 | 22 |
| Sin pre-entrenar v0 | `v0/runs/t3_scratch_s0` | 13 | 9 | 0,626 | 0,639 | 177 | — |
| Sin pre-entrenar con huecos | `v1_1/runs/t3_scratch_s0` | 6 | 1 | 0,631 | 0,637 | 166 | 10 |

## T4 (AUC MACRO)

| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |
|---|---|---|---|---|---|---|---|
| Transformer v0 | `v0/runs/t4_l2v_s0` | 15 | 15 | 0,766 | 0,773 | 178 | — |
| Transformer v0 | `v0/runs/t4_l2v_s1` | 10 | 10 | 0,767 | 0,771 | 175 | — |
| Transformer v0 | `v0/runs/t4_l2v_s2` | 15 | 13 | 0,768 | 0,773 | 176 | — |
| Transformer v1 | `v1_1/runs/v1pre/t4_l2v_s0` | 21 | 16 | 0,773 | 0,779 | 166 | 33 |
| Transformer v1 | `v1_1/runs/v1pre/t4_l2v_s1` | 12 | 7 | 0,770 | 0,775 | 166 | 19 |
| Transformer v1 | `v1_1/runs/v1pre/t4_l2v_s2` | 21 | 19 | 0,771 | 0,781 | 165 | 33 |
| Transformer v1.1 | `v1_1/runs/t4_l2v_s0` | 14 | 14 | 0,768 | 0,774 | 167 | 22 |
| Transformer v1.1 | `v1_1/runs/t4_l2v_s1` | 12 | 7 | 0,770 | 0,777 | 168 | 19 |
| Transformer v1.1 | `v1_1/runs/t4_l2v_s2` | 23 | 19 | 0,771 | 0,780 | 164 | 36 |
| GRU v0 | `v0/runs/t4_gru_s0` | 14 | 10 | 0,739 | 0,745 | 122 | — |
| GRU v0 | `v0/runs/t4_gru_s1` | 11 | 6 | 0,740 | 0,747 | 123 | — |
| GRU v0 | `v0/runs/t4_gru_s2` | 10 | 5 | 0,740 | 0,747 | 115 | — |
| GRU con huecos | `v1_1/runs/t4_gru_s0` | 8 | 3 | 0,734 | 0,741 | 111 | 19 |
| GRU con huecos | `v1_1/runs/t4_gru_s1` | 12 | 7 | 0,736 | 0,741 | 108 | 29 |
| GRU con huecos | `v1_1/runs/t4_gru_s2` | 18 | 13 | 0,738 | 0,747 | 110 | 41 |
| Sin pre-entrenar v0 | `v0/runs/t4_scratch_s0` | 22 | 18 | 0,683 | 0,686 | 177 | — |
| Sin pre-entrenar con huecos | `v1_1/runs/t4_scratch_s0` | 21 | 19 | 0,677 | 0,679 | 166 | 33 |

## T2C (AUC MACRO)

| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |
|---|---|---|---|---|---|---|---|
| Transformer v0 | `v0/runs/t2c_l2v_s0` | 25 | 24 | 0,740 | 0,741 | 155 | — |
| Transformer v0 | `v0/runs/t2c_l2v_s1` | 24 | 24 | 0,741 | 0,743 | 160 | — |
| Transformer v0 | `v0/runs/t2c_l2v_s2` | 24 | 20 | 0,740 | 0,740 | 169 | — |
| Transformer v1 | `v1_1/runs/v1pre/t2c_l2v_s0` | 22 | 18 | 0,745 | 0,745 | 159 | 35 |
| Transformer v1 | `v1_1/runs/v1pre/t2c_l2v_s1` | 24 | 19 | 0,741 | 0,741 | 161 | 38 |
| Transformer v1 | `v1_1/runs/v1pre/t2c_l2v_s2` | 24 | 20 | 0,744 | 0,742 | 161 | 38 |
| Transformer v1.1 | `v1_1/runs/t2c_l2v_s0` | 23 | 18 | 0,750 | 0,749 | 157 | 38 |
| Transformer v1.1 | `v1_1/runs/t2c_l2v_s1` | 20 | 19 | 0,747 | 0,750 | 162 | 32 |
| Transformer v1.1 | `v1_1/runs/t2c_l2v_s2` | 25 | 20 | 0,747 | 0,748 | 161 | 40 |
| GRU v0 | `v0/runs/t2c_gru_s0` | 12 | 10 | 0,709 | 0,707 | 110 | — |
| GRU con huecos | `v1_1/runs/t2c_gru_s0` | 23 | 18 | 0,712 | 0,709 | 106 | 54 |
| Sin pre-entrenar v0 | `v0/runs/t2c_scratch_s0` | 7 | 2 | 0,567 | 0,562 | 167 | — |
| Sin pre-entrenar con huecos | `v1_1/runs/t2c_scratch_s0` | 14 | 10 | 0,569 | 0,564 | 158 | 23 |

## T3D (AUC MACRO)

| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |
|---|---|---|---|---|---|---|---|
| Transformer v0 | `v0/runs/t3d_l2v_s0` | 21 | 16 | 0,666 | 0,647 | 172 | — |
| Transformer v0 | `v0/runs/t3d_l2v_s1` | 25 | 20 | 0,686 | 0,668 | 170 | — |
| Transformer v0 | `v0/runs/t3d_l2v_s2` | 28 | 23 | 0,680 | 0,662 | 189 | — |
| Transformer v1 | `v1_1/runs/v1pre/t3d_l2v_s0` | 15 | 10 | 0,680 | 0,664 | 178 | 12 |
| Transformer v1 | `v1_1/runs/v1pre/t3d_l2v_s1` | 17 | 17 | 0,691 | 0,673 | 177 | 14 |
| Transformer v1 | `v1_1/runs/v1pre/t3d_l2v_s2` | 20 | 20 | 0,686 | 0,667 | 176 | 17 |
| Transformer v1.1 | `v1_1/runs/t3d_l2v_s0` | 16 | 11 | 0,674 | 0,670 | 177 | 13 |
| Transformer v1.1 | `v1_1/runs/t3d_l2v_s1` | 15 | 10 | 0,686 | 0,669 | 178 | 12 |
| Transformer v1.1 | `v1_1/runs/t3d_l2v_s2` | 14 | 14 | 0,681 | 0,676 | 176 | 12 |
| GRU v0 | `v0/runs/t3d_gru_s0` | 18 | 13 | 0,671 | 0,652 | 132 | — |
| GRU con huecos | `v1_1/runs/t3d_gru_s0` | 21 | 16 | 0,680 | 0,657 | 122 | 25 |
| Sin pre-entrenar v0 | `v0/runs/t3d_scratch_s0` | 7 | 2 | 0,576 | 0,574 | 190 | — |
| Sin pre-entrenar con huecos | `v1_1/runs/t3d_scratch_s0` | 7 | 2 | 0,577 | 0,572 | 178 | 6 |

## T4C (AUL)

| Modelo | Corrida | Épocas | Mejor época | Val | Test | Secuencias/s | Minutos |
|---|---|---|---|---|---|---|---|
| Transformer v0 | `v0/runs/t4c_l2v_s0` | 17 | 12 | 0,695 | 0,703 | 171 | — |
| Transformer v0 | `v0/runs/t4c_l2v_s1` | 13 | 9 | 0,692 | 0,701 | 170 | — |
| Transformer v0 | `v0/runs/t4c_l2v_s2` | 20 | 15 | 0,694 | 0,703 | 169 | — |
| Transformer v1 | `v1_1/runs/v1pre/t4c_l2v_s0` | 17 | 14 | 0,694 | 0,701 | 162 | 27 |
| Transformer v1 | `v1_1/runs/v1pre/t4c_l2v_s1` | 14 | 9 | 0,691 | 0,699 | 161 | 23 |
| Transformer v1 | `v1_1/runs/v1pre/t4c_l2v_s2` | 13 | 13 | 0,691 | 0,700 | 161 | 21 |
| Transformer v1.1 | `v1_1/runs/t4c_l2v_s0` | 10 | 10 | 0,689 | 0,698 | 161 | 17 |
| Transformer v1.1 | `v1_1/runs/t4c_l2v_s1` | 14 | 9 | 0,693 | 0,701 | 161 | 23 |
| Transformer v1.1 | `v1_1/runs/t4c_l2v_s2` | 12 | 10 | 0,691 | 0,704 | 161 | 20 |
| GRU v0 | `v0/runs/t4c_gru_s0` | 20 | 19 | 0,673 | 0,682 | 111 | — |
| GRU con huecos | `v1_1/runs/t4c_gru_s0` | 16 | 11 | 0,672 | 0,683 | 108 | 38 |
| Sin pre-entrenar v0 | `v0/runs/t4c_scratch_s0` | 15 | 10 | 0,650 | 0,657 | 170 | — |
| Sin pre-entrenar con huecos | `v1_1/runs/t4c_scratch_s0` | 22 | 20 | 0,655 | 0,662 | 162 | 35 |
