# How to label gas cylinders

There is one class, `gas_cylinder`. It means any portable container made to hold gas under pressure.

**Label:** industrial cylinders (oxygen, acetylene, helium and so on), propane and butane bottles, camping gas cartridges and diving cylinders. Damaged or burst ones count too.

**Don't label:** aerosol cans, drums, pipes, kegs and big fixed tanks. Some of them look very similar, so take a second look.

Fire extinguishers are a special case. The brief lists them as a separate hazard, so if there is one in the image, leave the whole image out.

## Quick check

```mermaid
flowchart TD
    A["You see something that could be a cylinder"] --> B{"Is it a portable gas container?"}
    B -- "not sure" --> N["Open it in full size.<br>Still not sure? Note it and ask"]
    B -- "no" --> C{"Is it a fire extinguisher?"}
    C -- "yes" --> X["Leave the whole image out"]
    C -- "no" --> S["Don't label it"]
    B -- "yes" --> D{"Can you tell it apart<br>from the others?"}
    D -- "no" --> X
    D -- "yes" --> E{"Do you see about<br>a fifth of it or more?"}
    E -- "no" --> S
    E -- "yes" --> F{"Is the short side at least<br>10 px at 640 px?"}
    F -- "no" --> S
    F -- "yes" --> G["Draw a tight box<br>around the visible part"]
```

## Drawing the box

Draw the box around what you can see. If half of the cylinder is behind something, don't guess where the rest is. If a pole or a wheel splits it in two, it's still one cylinder, so use one box over both parts. If the image cuts it off, stop at the edge.

Keep it tight, all four sides should touch the cylinder. The valve, handles and protective cap belong to it. Regulators, gauges,trolleys and racks don't, and neither do shadows or things lying on top.

## Groups, small ones and hidden ones

Every cylinder you can tell apart gets its own box, and boxes can overlap. If they are packed so tightly that you can't separate them, don't use the image.

Skip a cylinder if you see less than about 20% of it. This happens a lot in back rows, where only the caps or handles are visible. Also skip it if its short side is under 10 px when the image is scaled to 640 px. The validator checks that one.

## Not sure?

Open the image in full size first. On a thumbnail, a yellow mug looked like a small cylinder. If you still can't tell, write it in `manifest.csv` and ask. Don't guess.

## What changed after the first 5 images

I labeled 5 images as a test and then fixed the rules. The first version didn't cover things lying on a cylinder or back rows where you only see the caps, and it wasn't clear where the valve ends and the regulator starts.
