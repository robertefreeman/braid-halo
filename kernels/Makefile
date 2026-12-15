
.PHONY: all clean sam31 music breeze2 sfx

all: sam31 music breeze2 sfx

sam31:
	$(MAKE) -C sam31 libhalo_sam.a

music:
	$(MAKE) -C music libhalo_music.a

breeze2:
	$(MAKE) -C breeze2 libhalo_breeze.a

sfx:
	$(MAKE) -C sfx libhalo_sfx.a

clean:
	$(MAKE) -C sfx clean
	$(MAKE) -C sam31 clean
	$(MAKE) -C music clean
	$(MAKE) -C breeze2 clean
