# Datos de referencia versionados

- `sp500_membership.csv`: fecha de entrada y salida de cada ticker en el S&P 500 desde 1996.
  Fuente: https://github.com/fja05680/sp500 (licencia MIT, (c) fja05680), archivo
  `sp500_ticker_start_end.csv`. Un ticker puede tener varias filas si entró y salió varias veces.

  Limitaciones: un mismo ticker puede haber pertenecido a empresas distintas en épocas
  distintas, y Yahoo solo da precios del dueño actual del ticker. Las empresas que
  desaparecieron casi nunca tienen precios en Yahoo. Por eso los resultados con este
  universo siguen siendo algo optimistas (sesgo de supervivencia parcial).
