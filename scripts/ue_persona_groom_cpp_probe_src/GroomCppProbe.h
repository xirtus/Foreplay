#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "GroomCppProbe.generated.h"

UCLASS()
class UGroomCppProbeCommandlet : public UCommandlet
{
	GENERATED_BODY()

public:
	virtual int32 Main(const FString& Params) override;
};
