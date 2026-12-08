"""Export fixed nested 100/182/500-class vocabularies, independent of test labels."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ovd.lexicon import full_lexicon, merge

# Real candidate nouns, deliberately including distractors across domains.
# The first 182 entries preserve the original repository's vocabulary order.
EXTRA = """
ant,bee,butterfly,beetle,dragonfly,grasshopper,spider,scorpion,snail,slug,
earthworm,crab,lobster,shrimp,octopus,squid,jellyfish,starfish,sea urchin,
shark,dolphin,whale,seal,walrus,penguin,ostrich,flamingo,swan,goose,turkey,
parrot,eagle,owl,woodpecker,peacock,bat,fox,wolf,bear,lion,tiger,leopard,
cheetah,elephant,giraffe,zebra,rhinoceros,hippopotamus,deer,moose,goat,
camel,llama,alpaca,kangaroo,koala,panda,monkey,gorilla,chimpanzee,lemur,
squirrel,chipmunk,hamster,guinea pig,hedgehog,raccoon,otter,beaver,skunk,
turtle,tortoise,crocodile,alligator,lizard,iguana,chameleon,snake,frog,toad,
pear,peach,plum,apricot,cherry,strawberry,blueberry,raspberry,grape,
pineapple,mango,papaya,kiwi,lemon,lime,grapefruit,coconut,pomegranate,
avocado,fig,date,melon,cantaloupe,tomato,potato,sweet potato,carrot,
radish,turnip,beetroot,onion,garlic,ginger,cabbage,lettuce,spinach,
broccoli,cauliflower,cucumber,zucchini,eggplant,pumpkin,bell pepper,
chili pepper,corn,pea,green bean,asparagus,celery,mushroom,olive,
egg,cheese,butter,yogurt,milk,sausage,steak,bacon,ham,salmon,tuna,
sushi,sandwich,hamburger,hot dog,taco,burrito,noodles,pasta,dumpling,
rice,pancake,waffle,croissant,bagel,donut,cookie,biscuit,muffin,
chocolate,candy,ice cream,popcorn,pretzel,almond,walnut,peanut,
cashew,pistachio,hazelnut,chestnut,sunflower seed,coffee bean,tea bag,
teapot,coffee pot,measuring cup,measuring spoon,ladle,spatula,tongs,
whisk,rolling pin,cutting board,colander,strainer,grater,peeler,
corkscrew,can opener,bottle opener,frying pan,saucepan,stockpot,
wok,baking tray,kitchen scale,toaster,dishwasher,food processor,
juicer,pressure cooker,slow cooker,waffle maker,bread maker,
oven mitt,apron,napkin,tablecloth,placemat,coaster,tray,pitcher,
vase,candle,candlestick,lantern,flashlight,matchbox,lighter,
alarm clock,wall clock,calendar,picture frame,painting,sculpture,
figurine,statue,globe,map,compass,binoculars,telescope,microscope,
magnifying glass,test tube,beaker,flask,funnel,pipette,petri dish,
centrifuge,bunsen burner,balance scale,caliper,micrometer,ruler,
protractor,set square,abacus,calculator,stapler,staple remover,
hole punch,paper clip,binder clip,rubber band,eraser,sharpener,
marker,highlighter,crayon,paintbrush,paint palette,scissors,
adhesive tape,glue stick,envelope,folder,binder,clipboard,
document scanner,photocopier,shredder,laminator,label maker,
microphone,webcam,tablet,smartwatch,game controller,game console,
virtual reality headset,stylus,touchpad,hard drive,solid state drive,
memory card,usb flash drive,memory module,motherboard,processor,
network switch,modem,antenna,satellite dish,extension cord,power strip,
power adapter,electrical outlet,light switch,light bulb,fluorescent tube,
led strip,solar panel,battery,generator,transformer,electric motor,
resistor,capacitor,diode,transistor,integrated circuit,fuse,relay,
hammer,mallet,pliers,wire cutter,wire stripper,socket wrench,
ratchet,allen key,hand saw,hacksaw,circular saw,jigsaw,chisel,
file,sandpaper,clamp,vice,level,tape measure,paint roller,
paint can,ladder,step stool,toolbox,tool belt,nail,screw,bolt,
nut,washer,hinge,padlock,key,keychain,door handle,doorknob,
wheelbarrow,shovel,spade,rake,hoe,watering can,garden hose,
lawn mower,leaf blower,pruning shears,flowerpot,seed tray,
watering sprinkler,broom,dustpan,mop,bucket,sponge,scrub brush,
vacuum cleaner,washing machine,clothes dryer,ironing board,iron,
laundry basket,clothes hanger,coat rack,shoe rack,doormat,rug,
carpet,ottoman,armchair,rocking chair,stool,bookshelf,nightstand,
dresser,chest of drawers,coffee table,dining table,workbench,
crib,high chair,stroller,wheelchair,crutch,walking stick,
basketball,football,soccer ball,tennis ball,baseball,volleyball,
golf ball,tennis racket,badminton racket,baseball bat,golf club,
skateboard,roller skate,ice skate,ski,snowboard,surfboard,
paddle,oar,kayak,canoe,life jacket,swimming goggles,diving mask,
bicycle helmet,safety helmet,knee pad,elbow pad,boxing glove,
barbell,dumbbell,kettlebell,yoga mat,treadmill,exercise bike,
guitar,violin,cello,double bass,piano,electronic keyboard,flute,
clarinet,saxophone,trumpet,trombone,tuba,drum,tambourine,
cymbal,harmonica,accordion,harp,ukulele,banjo,maraca,xylophone,
shirt,t-shirt,blouse,sweater,hoodie,jacket,coat,raincoat,vest,
trousers,jeans,shorts,skirt,dress,sock,boot,sandal,slipper,
sneaker,tie,belt,scarf,mitten,necklace,bracelet,earring,ring,
wallet,purse,duffel bag,tote bag,briefcase,lunch box,pencil case,
first aid kit,bandage,syringe,medical mask,oxygen cylinder,
ambulance,fire engine,police car,taxi,tractor,excavator,bulldozer,
crane,cement mixer,road roller,helicopter,rocket,submarine,
ferry,sailboat,speedboat,hot air balloon,cable car,tram,
parking meter,parking cone,traffic barrier,manhole cover,
mailbox,phone booth,bus stop,railway signal,ticket machine,
turnstile,escalator,elevator,handrail,balcony,chimney,roof,
tent,sleeping bag,hammock,camping stove,cooler,picnic basket
""".replace("\n", "").split(",")


def experiment_lexicon(size, exclude=()):
    excluded = {name.strip().lower() for name in exclude}
    names = [n for n in merge(full_lexicon(), EXTRA) if n not in excluded]
    if not 2 <= size <= len(names):
        raise ValueError(f"size must be in [2, {len(names)}]")
    return names[:size]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=[100, 182, 500], default=500)
    parser.add_argument("--out", required=True)
    parser.add_argument("--exclude-label", action="append", default=[], help="predeclared held-out unknown class; repeatable")
    args = parser.parse_args()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(experiment_lexicon(args.size, args.exclude_label)) + "\n", encoding="utf-8")
    print(f"Exported {args.size} distinct candidates to {path}")


if __name__ == "__main__":
    main()
