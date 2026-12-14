# latent-earth-one-block

Analysis code of a study of the native MLP neurons of one block of FLUX.2 [dev]: how the 18,432 neurons of a block
answer where a building element is drawn in an image. The images are the public corpus Latent Earth
(doi:10.57967/hf/10090).

Paper: Daniel Koehler, *A Neuron Is Not a Feature, and a Feature Has No Edge: Building Elements in One Block of FLUX.2*,
preprint, 2026 (link to follow).

Data: Daniel Koehler, *Latent Earth Microscope: Neurons and Features of Architecture in FLUX.2* [Data set], Hugging Face, 2026,
[doi:10.57967/hf/12446](https://doi.org/10.57967/hf/12446).

The code is as it was run, with the paths of the machines replaced: `//DATA` is the
folder of the captures, `ROOT` the working folder, `HOME` a user folder. It will not run as it stands without the captures.

- `model/`: the hooks that record the MLP neurons while the model draws (`le_flux_hook.py`, with the edits of the
  intervention), the dictionary (`le_block_dict.py`, its planted test) and the TopK autoencoder (`le_generator_sae.py`).
- `marking/`: the readers' brief, the picture with the grid, rectangles into cells.
- `analysis/`: the counts at the marks, the controls, the shape of the shift and the bars, the dictionaries at the marked
  elements, the blind count and its second count.
- `intervention/`: how the test images, neuron lists and direction were fixed, and the layout of the blind reading.
- `figures/`: the drawn figures.

`le_generator_sae.py` imports `le_microscope.py` of the study's working repository; it is not here.

Not here: the images, the marks, the tables of results, the captures (157 GB), the scripts of the census and of the first counts
at the neurons' own spots.

Licence: MIT (`LICENSE`), for the code only.
