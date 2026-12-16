# data/raw/epub — EPUBs

Coloque seus arquivos `.epub` nesta pasta.

- A ingestão lê o texto dos capítulos/seções (HTML), ignorando itens de navegação
  (`nav`/`toc`), scripts e estilos.
- O título vem de `DC:title`; o nome de cada segmento vem do primeiro `h1`/`h2`/`h3`.
- EPUBs corrompidos ou protegidos por DRM não são extraíveis: substitua o arquivo.
