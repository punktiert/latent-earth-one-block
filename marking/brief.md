# Marking building elements on a grid: brief for a reader

You mark where five building elements are in photographs, on a grid of 48 x 48 cells. This is careful visual
work for a research study; the marks are compared with a person's marks cell by cell. Nothing else about the
study matters for the task, and you are not told it on purpose.

## The pictures

`ROOT\Paper\marking\readers\ruler\<name>.jpg`, one per picture (for example `p003.jpg`).
Each is a photograph of 48 x 48 cells with the grid drawn on it. Row numbers (0 at the top, 47 at the bottom)
stand at the left and right edges; column numbers (0 at the left, 47 at the right) stand at the top and bottom
edges. Every fourth line is brighter. Open the pictures with the Read tool, **at most three pictures in one
message**; more than that and they do not reach you.

## The five elements

Mark every instance you can see, large or small, near or far. A cell belongs to an element when the element
fills about a quarter of the cell or more.

- **chimney**: the chimney stack and its pots, above the roof.
- **pole**: a utility pole (electricity, telephone) with its crossarms. Not the wires.
- **downpipe**: a rainwater downpipe on a wall, and a gutter along the eaves.
- **dormer**: a dormer window standing out of a roof: the whole dormer with its window.
- **lamp**: a street lamp, a lantern or a wall lamp, with its post or bracket.

A picture may hold none of them: then every list is empty. Most pictures hold only one or two kinds.

## How to give the marks

For each instance one or more rectangles of cells: `[first_row, last_row, first_col, last_col]`, all four
numbers inclusive. A chimney three cells wide and four high may be one rectangle; a leaning pole or a long
gutter is better as several small rectangles that follow it, so that no rectangle holds much that is not the
element. Read the numbers from the edges of the picture; follow the brighter lines to the edge to count.
Thin things (a pole, a downpipe) are usually one cell wide: do not make them wider than they are.

Before you write a picture's marks, look again at each rectangle against the numbers at the edge and correct
it if it is a cell off. Being one cell off is the usual mistake.

## Two flags

- `"unsure": true` when you are not sure that something you marked is the element (say what in `"note"`).
- `"off": true` when the picture shows a person, readable lettering or a sign, a flag, a place of worship, a
  monument or the like. Still mark it.

## The result

Write one JSON file with the Write tool, at the path you are given, of this form, with every picture of your
list in it:

```json
{
 "p000": {"chimney": [[5, 8, 30, 31], [6, 8, 40, 41]], "pole": [], "downpipe": [[20, 33, 12, 12]], "dormer": [],
          "lamp": [], "unsure": false, "off": false, "note": ""}
}
```

(`p000` is not a picture; the numbers show the form only.) Write the file as you go, after every six
pictures or so, so that nothing is lost; the last write must hold all pictures. Do not open any other file in
that folder or its parent, and do not look for other people's marks: the comparison needs yours to be your
own. Your final message: how many pictures you marked, how many held each element, and any picture you could
not read.
