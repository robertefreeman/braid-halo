
.PHONY: all clean sam31 music breeze2 sfx ditto dory2

all: sam31 music breeze2 sfx ditto dory2

sam31:
	$(MAKE) -C sam31 libhalo_sam.a

music:
	$(MAKE) -C music libhalo_music.a

breeze2:
	$(MAKE) -C breeze2 libhalo_breeze.a

sfx:
	$(MAKE) -C sfx libhalo_sfx.a

ditto:
	$(MAKE) -C ditto libhalo_ditto.a

dory2:
	$(MAKE) -C dory2 libhalo_dory2.a

clean:
	$(MAKE) -C ditto clean
	$(MAKE) -C sfx clean
	$(MAKE) -C sam31 clean
	$(MAKE) -C music clean
	$(MAKE) -C breeze2 clean
	$(MAKE) -C dory2 clean
